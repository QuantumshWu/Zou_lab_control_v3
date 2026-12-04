//! The scout (FINAL_8state_pipeline §2.2; spec `18_solve.md` §2; owner of "梯子、第一级、侦察", `20_ownership.md` §1).
//!
//! - **The model**: G, before its tables are bought.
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
//!   【R2 §2.3】. Both read at every analysis candidate (`Runner::candidates`), the run level's states kept, the
//!   companion's not. The pair reads the step error per look (the pilot's same function, `pilot::pair`), from which
//!   the pilot takes its first level (`pilot::first_rung`).
//! - **`Scouted`**: the trajectories, the companions, the τ/2τ readings and the walked nodes the tables are bought on.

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
use motion_stats::Read;
use motion_step::{stable, Outcome, Stability, Trajectory};

/// The scout's groups: 11, the pilot's 88 trajectories 【R2 §2.3】 (a constant derived from the pilot's size).
pub(crate) const SCOUT_GROUPS: usize = 11;

/// The scout's result (spec §2).
#[derive(Clone, Debug)]
pub struct Scouted {
    /// The trajectories and their run-level outcomes (τ₀), in trajectory order.
    pub runs: Vec<(Trajectory, Outcome)>,
    /// The companion level's outcomes (2τ₀), the same trajectories.
    pub companions: Vec<Outcome>,
    /// τ₀ (µs).
    pub tau: f64,
    /// The τ/2τ step-error readings per look (`pilot::pair`).
    pub step_reads: Vec<Read>,
    /// Every trajectory's `Outcome::walked` reduced in trajectory order (`13_node.md` §2.4): the tables' purchase.
    pub walked: Walked,
}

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
    (0..SCOUT_GROUPS).map(|g| (g * GROUP) as u64).collect()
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

/// The scout on G (spec §2). Owner: "侦察". Guarantee: 11 pairs at the ladder's first level τ₀ and 2τ₀ with common
/// random numbers; their step-error readings and walked nodes. Work: the trajectories', counted.
pub(crate) fn scout(runner: &Runner, model: &Model, ladder: &Ladder, outbox: &mut Outbox) -> Result<(Scouted, Work), String> {
    let _kt = motion_core::kt::enter(motion_core::kt::SCOUT);
    let rung = ladder.first;
    outbox.stage(Stage::Scout { rung, tau: ladder.rungs[rung] });
    let tau = ladder.rungs[rung];
    let numbers = scout_numbers();
    let assembly = Assembly { method: "侦察中".into(), ..Assembly::default() };
    let accounting = Accounting { model, errors: None, settled: None };
    let mut progress = Progress::default();
    let mut runs = Vec::new();
    let candidates = runner.candidates();
    let mut work = runner.run_chunked(model, &numbers, tau, Ask { points: &candidates, states: true }, &mut runs, &mut |done| {
        interim(runner, &accounting, &assembly, done, tau, &mut progress, outbox)
    });
    let (companions, w) = runner.run(model, &numbers, 2.0 * tau, Ask { points: &candidates, states: false });
    work += w;
    let companions: Vec<Outcome> = companions.into_iter().map(|(_, o)| o).collect();
    let paired: Vec<(Trajectory, Outcome)> = runs.iter().map(|(t, _)| t.clone()).zip(companions.iter().cloned()).collect();
    let _ktp = motion_core::kt::enter(motion_core::kt::SCOUT_PAIR);
    let (read, _) = pair(runner.setup.hbar_over_mass, runner.schedule, &candidates, &runs, &paired, None);
    work += read.work;
    drop(_ktp);
    motion_core::trace::line("scout", || {
        let tau_star = ladder.rungs[first_rung(ladder, tau, &read.reads)];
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
    // The walked nodes of the scout's trajectories, reduced in their numbers' order (`18_solve.md` §2): the tables'
    // samples and low end.
    let walked = Walked::reduce(runs.iter().map(|(_, o)| &o.walked));
    Ok((Scouted { runs, companions, tau, step_reads: read.reads, walked }, work))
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
