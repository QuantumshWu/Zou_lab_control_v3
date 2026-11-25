//! The judgement of a candidate, the choice and the paths' count (spec `17_select.md` §3–§5). Owner
//! (`20_ownership.md` §1–§2) of "完整、W、选择、缓存" and "路径数", and of the judgements "候选完整与否"
//! (`judge`), "加不加倍路径" and "补不补跑侦察" (`paths_needed`), "选哪个 P" (`select`).
//!
//! **One candidate** (§3): complete when, at every analysis time and output, its A plus what the exact model would
//! also have is within the target by the evidence. A complete candidate's work W = the trajectories the product needs
//! (from R² = ε² − A² − c² and N^{−1/2}) × its work per trajectory over the run (the scout's work per µs).
//!
//! **The choice** (§4): G first; G undecided, first the doubling (§5). Otherwise in the nomination's order to the
//! first complete; a nomination undecided on the way stops for the doubling. Among the complete, by least W (no model
//! error, at the first step level), each whose W's lower bound is below the least W found gets a short scout at its
//! own step for its work per µs. P = the complete candidate of least W. The choice is cached in the process by the
//! request without its times; the same scene solved again uses it, the stage message Select sent as usual. Every
//! candidate's accounts, work and outcome, and every stage's time, go into the run record.
//!
//! **The paths' count by evidence** (§5): from `WALKS` = 4. For an undecided candidate with n paths, mean |mean|,
//! account, SE se, t quantile q and target: |mean| + account ≥ target fails it (next nomination); else n_pass =
//! n·(q·se/(target − |mean| − account))². Double where the work to reach n_pass paths is less than what deciding saves:
//! this round 2n (n_pass if below, rounded up). The extra work = (the reference's + the judged candidates')
//! × (n_pass − n)/n plus G's top-up trajectories; the saving = the undecided candidate's W at its account's lower end
//! minus the least W found (or the 32-state W), the largest. Paths beyond the scout's trajectories: G topped up at
//! the scout's predicted τ*_G, single stratum, by `scout`'s same function, numbered as a group prefix (`TopUp`). After
//! a doubling every candidate is judged again on the new paths; still undecided at the stop, booked at its direct
//! part's upper end, the reason "不划算".

use crate::convert::ModelErrors;
use crate::nominate::{Candidate, Chain};
use motion_core::Work;
use motion_model::{Model, Retained};
use motion_stats::Read;
use motion_step::{Outcome, Trajectory};

/// The scout's result as the selection reads it (skeleton-added here: `02_pipeline.md` step 6 names `Scouted` the
/// output of `motion-solve::scout`, but motion-select reads it and cannot depend on motion-solve; motion-solve
/// re-exports this type).
#[derive(Clone, Debug)]
pub struct Scouted {
    /// The model scouted (G, or the chain's model above it).
    pub p: Retained,
    /// The trajectories and their run-level outcomes (τ₀), in trajectory order; stored states for the paths.
    pub runs: Vec<(Trajectory, Outcome)>,
    /// The companion level's outcomes (2τ₀), the same trajectories.
    pub companions: Vec<Outcome>,
    /// τ₀ (µs).
    pub tau: f64,
    /// The τ/2τ step-error readings per analysis window.
    pub step_reads: Vec<Read>,
    /// The predicted G step τ*_G (µs).
    pub tau_star: f64,
    /// The work per µs at τ₀ and 2τ₀.
    pub work_per_us: (f64, f64),
    /// Every trajectory's loss time (µs), none where held.
    pub loss_times: Vec<Option<f64>>,
}

/// The scout's top-up (skeleton-added: `17_select.md` §5 calls `scout`'s same function, owned by motion-solve).
pub trait TopUp {
    /// n more G trajectories at τ*_G, single stratum, numbered as the next group prefix (`18_solve.md` §2).
    fn top_up(&mut self, scouted: &mut Scouted, n: usize) -> Result<Work, String>;
}

/// A candidate's verdict (spec §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judgement {
    Complete,
    Incomplete,
    Undecided,
}

/// The choice (spec §7).
#[derive(Clone, Debug)]
pub struct Choice {
    /// P.
    pub p: Retained,
    /// Every reading's A per output time.
    pub accounts: Vec<ModelErrors>,
    /// The run record of the selection (`20_ownership.md` §3; reader: the result's notes).
    pub record: Vec<(Candidate, Judgement, Work)>,
}

impl Choice {
    /// Every reading's A at time t, linear between the output times (spec §7). Work: none counted.
    pub fn at(&self, t: f64) -> ModelErrors {
        todo!()
    }
}

/// One candidate's verdict on its accounts (spec §3; judgement "候选完整与否"). Precondition: `errors` the
/// candidate's A per output time; `reads` per look the reading of A plus what the exact model would also have (c and
/// the strict bounds); `targets` per look. Guarantee: Complete only when every look is within its target by the
/// evidence. Work: per look one `Read::judge`.
pub fn judge(errors: &[ModelErrors], reads: &[Read], targets: &[f64]) -> Judgement {
    todo!()
}

/// The paths the next round takes, or none to stop (spec §5; judgements "加不加倍路径", "补不补跑侦察"). Inputs: n,
/// |mean|, account, se, q and target of the undecided candidate; the extra and saved work. Guarantee: 2n, or n_pass
/// rounded up where below 2n, only where the extra work is less than the saving. Work: a few.
pub fn paths_needed(n: usize, mean: f64, account: f64, se: f64, q: f64, target: f64, extra_work: f64, saving: f64) -> Option<usize> {
    todo!()
}

/// The choice of P (spec §4; judgement "选哪个 P"). Owner: "完整、W、选择、缓存". Precondition: `scouted` on the
/// chain's model; `build` makes a candidate's `Model`; `top_up` runs more G trajectories. Guarantee: P the complete
/// candidate of least W, or the chain's top; the record complete; cached by the request without its times. `exclude`
/// the models neither nominated nor judged (a recheck that failed, `17_select.md` §6: motion-solve selects again with
/// the failed P excluded). Work: the paths', the conversions' and the short scouts', counted.
pub fn select(
    scouted: &mut Scouted,
    chain: &Chain,
    exclude: &[Retained],
    build: &dyn Fn(&Retained) -> Result<Model, String>,
    top_up: &mut dyn TopUp,
) -> Result<(Choice, Work), String> {
    todo!()
}
