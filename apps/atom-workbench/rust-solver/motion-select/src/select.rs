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


mod errors;
mod need;
mod strata;

pub(crate) use errors::{errors, relative_scattering, Look, OfG};
pub(crate) use strata::{at_spacing, draw, with_late};

use crate::convert::ModelErrors;
use crate::nominate::{nominate, Candidate, Chain};
use crate::paths::{self, Accounts};
use motion_atom::Atom;
use motion_core::units::{CONFIDENCE, WALKS};
use motion_core::{Vec3, Work, C64};
use motion_model::{Model, Retained};
use motion_stats::{normal_tail, Quantity, Read, Verdict};
use motion_step::{Outcome, Trajectory};
use std::sync::Arc;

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
    /// The walked nodes' reduction (`18_solve.md` §2: every trajectory's `Outcome::walked` reduced in trajectory order
    /// by the solve, for the tables' purchase, `13_node.md` §2.4). The selection does not read it.
    pub walked: motion_model::Walked,
}

/// The scout's top-up (skeleton-added: `17_select.md` §5 calls `scout`'s same function, owned by motion-solve).
pub trait TopUp {
    /// n more G trajectories at τ*_G, single stratum, numbered as the next group prefix (`18_solve.md` §2).
    fn top_up(&mut self, scouted: &mut Scouted, n: usize) -> Result<Work, String>;
}

/// One run-level trajectory's state at a time, as the selection reads it beyond the readings (`Walks::state_at`).
#[derive(Clone, Debug, PartialEq)]
pub struct WalkState {
    /// The time (µs).
    pub t: f64,
    /// Whether the atom is held there.
    pub held: bool,
    /// Position (µm) and wave number (1/µm).
    pub r: Vec3,
    pub kappa: Vec3,
    /// The ground block of ρ/tr ρ, coherences included (GROUND × GROUND, row-major, trace one).
    pub ground: Vec<C64>,
}

/// What the selection reads of run-level trajectories and of a candidate's cost that only the solve can give
/// (the coordinator's interface of 2026-11-25; motion-solve implements it, as it does `TopUp`): the state of a walk at
/// any time by its replay (`16_refold_paths.md` §9: the nodes when h is halved; §10: the start's full ground block),
/// and a candidate's work per µs from a short scout at its own step (`17_select.md` §4 step 3).
pub trait Walks {
    /// The state of the run `run` at t, replayed from its last checkpoint before t (`14_step.md` §10): bit-equal to
    /// the run's own. Precondition: `run` one of the runs this implementation was made for (the scout's on its model at
    /// τ₀, or the pilot's on P at its τ), t within the run. Work: the replay's, not returned (the solve counts it).
    fn state_at(&self, run: &(Trajectory, Outcome), t: f64) -> Result<WalkState, String>;
    /// LIMIT-G round 6 research: the states at ascending times, by default one `state_at` each.
    fn states_at(&self, run: &(Trajectory, Outcome), times: &[f64]) -> Result<Vec<WalkState>, String> {
        times.iter().map(|&t| self.state_at(run, t)).collect()
    }
    /// The work per µs of a short scout of `candidate` at its own first-level step (`17_select.md` §4 step 3).
    fn scout_cost(&mut self, candidate: &Model) -> Result<(f64, Work), String>;
    /// `candidate` priced at the ladder's first rung, the longest step its own scout may stand at (the prototype's
    /// `priced_with`, solve.rs l.2733), against the cap `cap` (work per µs; ∞ for none): below it, its work per µs; the
    /// share of the states it takes no step from (a fold that runs away there, `14_step.md` §8), in [0, 1], weighed by
    /// dwell as the price is; and this pricing's counted work. Past it, the work spent to know so -- the pricing may stop
    /// there (the price only decides whether a least W stands below the least found, spec 17 §4 step 3).
    fn first_rung_cost(&mut self, candidate: &Model, cap: f64) -> Result<Price, String>;
    /// LIMIT-G round 9 research (ZLC_TOTAL): the first-rung price on k walked states drawn by dwell -- its mean work
    /// per µs, that mean's standard error, the share no step is taken from, the probes' work. By default the whole
    /// price, its error none.
    fn sample_cost(&mut self, candidate: &Model, _k: usize) -> Result<(f64, f64, f64, Work), String> {
        match self.first_rung_cost(candidate, f64::INFINITY)? {
            Price::Below { per_us, share, work } => Ok((per_us, 0.0, share, work)),
            Price::Above { .. } => Err("priced past no cap".into()),
        }
    }
    /// LIMIT-Y3 research (ZLC_Y3PRICE=batch): several candidates' `sample_cost` at once; by default one by one.
    fn sample_cost_many(&mut self, candidates: &[&Model], k: usize) -> Result<Vec<Result<(f64, f64, f64, Work), String>>, String> {
        Ok(candidates.iter().map(|c| self.sample_cost(c, k)).collect())
    }
}

/// A first-rung price against its cap (`Walks::first_rung_cost`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Price {
    /// Below the cap: the work per µs, the share no step is taken from, the pricing's counted work.
    Below { per_us: f64, share: f64, work: Work },
    /// At or past the cap: the counted work spent to know so.
    Above { work: Work },
}

/// The floors of the targets (`01_principles.md` §2), computed by the solve from the scout (the photons' mean k²
/// from `Outcome::photon_k2`/`jumps`) and the reported trap: T_sc (µK) and the shortest temperature window's half
/// width h (µs). The temperature's allowance √((0.1·T)² + T_sc²); the velocity's floor v_sc = √(k_B·T_sc/m), the
/// push's v_sc/h.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Floors {
    pub t_sc: f64,
    pub half_width: f64,
}

/// A candidate's verdict (spec §3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Judgement {
    Complete,
    Incomplete,
    Undecided,
}

/// What the recheck needs of the selection (crate-internal).
#[derive(Clone, Debug)]
pub(crate) struct Context {
    pub reference: Model,
    pub chosen: Model,
    pub atom: Arc<Atom>,
    /// The output times read, the last round's path count, L, the run's length, τ_mem, and the node spacing and
    /// sub-steps the paths took (the probe's, halved where asked).
    pub times: Vec<f64>,
    pub n: usize,
    pub spacing: f64,
    pub substeps: usize,
    pub length: f64,
    pub run: f64,
    pub memory: f64,
    /// τ₀, the windows' grid's anchor (spec §9.1).
    /// The trajectories' step τ₀ the windows are cut by (`strata::grid`).
    pub step: f64,
    pub anchor: f64,
    /// The targets' floors.
    pub floors: Floors,
    /// The chosen candidate's looks (A without e_path) and e_path per look.
    pub looks: Vec<Look>,
    pub e_path: Vec<f64>,
}

/// The choice (spec §7).
#[derive(Clone, Debug)]
pub struct Choice {
    /// P.
    pub p: Retained,
    /// Every reading's A per output time.
    pub accounts: Vec<ModelErrors>,
    /// The run record of the selection (`20_ownership.md` §3; reader: the result's notes): every candidate judged,
    /// its verdict and its work W (none for a candidate not complete).
    pub record: Vec<(Candidate, Judgement, Work)>,
    /// The candidates judged incomplete because their model, walk or short scout could not be made, each with the
    /// reason (English; reader: the result's notes, through the run record's candidates). A candidate the
    /// selection cannot make is its own verdict, not the solve's failure (`01_principles.md` §3.2).
    pub failures: Vec<(Retained, String)>,
    /// What the recheck reads (none for a choice that needs none, e.g. the 32-state top).
    pub(crate) context: Option<Arc<Context>>,
}

#[cfg(feature = "testing")]
impl Choice {
    /// A choice given, not selected (feature `testing`: motion-solve's measurement entry `measure::measure` measures the scout,
    /// pilot and product run on a model named outright): P, no accounts (A unmeasured), no record, nothing to recheck.
    pub fn given(p: Retained) -> Choice {
        Choice { p, accounts: Vec::new(), record: Vec::new(), failures: Vec::new(), context: None }
    }
}

impl Choice {
    /// Every reading's A at time t, linear between the output times, held beyond the first and the last (spec §7).
    /// Work: none counted.
    pub fn at(&self, t: f64) -> ModelErrors {
        let a = &self.accounts;
        if a.is_empty() {
            return ModelErrors { t, entries: Vec::new() };
        }
        let i = a.iter().position(|e| e.t >= t);
        let (lo, hi, s) = match i {
            None => (a.len() - 1, a.len() - 1, 0.0),
            Some(0) => (0, 0, 0.0),
            Some(i) => (i - 1, i, (t - a[i - 1].t) / (a[i].t - a[i - 1].t)),
        };
        let entries = a[lo]
            .entries
            .iter()
            .zip(&a[hi].entries)
            .map(|(x, y)| (x.0, x.1 + s * (y.1 - x.1), x.2 + s * (y.2 - x.2)))
            .collect();
        ModelErrors { t, entries }
    }
}

/// The family's two-sided tail at the confidence z.
fn tail() -> f64 {
    normal_tail(CONFIDENCE).0
}

/// One candidate's verdict on its accounts (spec §3; judgement "候选完整与否"). Precondition: `reads` per look the
/// reading of A plus what the exact model would also have; `targets` per look; `errors` the candidate's A per output
/// (checked for presence only: its parts are in the reads). Guarantee: Complete only when every look is within its
/// target by the evidence (the family's Šidák rule, `Read::family`), Incomplete when one is beyond, else Undecided.
/// Work: per look one `Read::judge`.
pub fn judge(errors: &[ModelErrors], reads: &[Read], targets: &[f64]) -> Judgement {
    if reads.is_empty() {
        return if errors.is_empty() { Judgement::Undecided } else { Judgement::Complete };
    }
    match Read::family(reads, targets, tail()) {
        Verdict::Within => Judgement::Complete,
        Verdict::Beyond => Judgement::Incomplete,
        Verdict::Unclear => Judgement::Undecided,
    }
}

/// The paths the next round takes, or none to stop (spec §5; judgements "加不加倍路径", "补不补跑侦察"). Inputs: n,
/// |mean|, account, se, q and target of the undecided candidate; `extra(n_pass)` the work to reach n_pass paths (the
/// reference's and the judged candidates' × (n_pass − n)/n, plus G's top-up); `saving` the work deciding saves.
/// Guarantee: none where |mean| + account ≥ target (the candidate fails) or the extra work is not less than the
/// saving; else 2n, or n_pass rounded up where below 2n (at least n + 1). Work: a few.
pub fn paths_needed(n: usize, mean: f64, account: f64, se: f64, q: f64, target: f64, extra: &dyn Fn(f64) -> f64, saving: f64) -> Option<usize> {
    let room = target - mean - account;
    if room <= 0.0 {
        return None;
    }
    let n_pass = n as f64 * (q * se / room).powi(2);
    if !n_pass.is_finite() || extra(n_pass) >= saving {
        return None;
    }
    let next = if n_pass < 2.0 * n as f64 { (n_pass.ceil() as usize).max(n + 1) } else { 2 * n };
    Some(next)
}

/// LIMIT-G round 7 (ZLC_UNIFIED): the family rule's one quantile where a candidate is to be shown within -- each look's
/// own two-sided t at its ν (`Read::family`: within at one look, the intersection of the looks' tests), the quantile
/// the verdict reads, the paths' estimate reads and the stop's booking reads.
/// LIMIT-G round 9 research: the selection by the whole cost (`ZLC_TOTAL`).
pub(crate) fn total() -> bool {
    std::env::var("ZLC_TOTAL").is_ok()
}
pub(crate) fn unified() -> bool {
    std::env::var("ZLC_UNIFIED").is_ok()
}
fn within_q(nu: f64) -> f64 {
    motion_stats::student_t_quantile(nu, 0.5 * tail())
}
/// The family's far end of a read: max(x, 0) + t(ν)·SE, what `Read::judge` compares with the bound for "within".
fn far_end(r: &Read) -> f64 {
    r.x.max(0.0) + within_q(r.nu) * r.se
}
/// LIMIT-M4: the near end W's lower end takes -- at W's quantile: the family's t(ν) under ZLC_M4NEED (the product's A
/// is booked at it), CONFIDENCE before.
fn near_end(r: &Read) -> f64 {
    if crate::study::m4need() { (r.x - within_q(r.nu) * r.se).max(0.0) } else { r.least(CONFIDENCE) }
}
/// LIMIT-M4 (ZLC_M4NEAR): the near end the verdict does not exclude -- x less the family's Šidák quantile times SE
/// (what `Read::family` reads for "beyond", over m looks capped as there): an undecided look may lie as low as this.
fn family_near(r: &Read, m: usize) -> f64 {
    let n_family = std::env::var("ZLC_FAMILY_N").ok().and_then(|v| v.parse::<usize>().ok()).map_or(m, |n| n.min(m)).max(1);
    let t = motion_stats::student_t_quantile(r.nu, 0.5 * motion_stats::sidak(tail(), n_family));
    (r.x - t * r.se).max(0.0)
}
/// LIMIT-M4 (ZLC_M4NEAR): W's lower end on that same supposition -- every look at the near end the verdict does not
/// exclude (`family_near` on the verdict's own reads), the N as `work_of` takes it.
fn work_near(spreads: &need::Spreads, looks: &[Look], reads: &[Read], errs: &[ModelErrors], per_trajectory: f64) -> f64 {
    let m = reads.len();
    let near: Vec<f64> = reads.iter().map(|r| family_near(r, m)).collect();
    let at = |l: &Look| looks.iter().position(|x| std::ptr::eq(x, l)).map_or(0.0, |i| near[i]);
    if crate::study::m4need() {
        spreads.need_product(looks, &|l| at(l) + booked(errs, l).1) * per_trajectory
    } else {
        spreads.need(looks, &|l| at(l)) * per_trajectory
    }
}
/// LIMIT-M4: the model error a look's entry books for the product (A, none where the entry is missing) and its e_path.
fn booked(errs: &[ModelErrors], l: &Look) -> (Option<f64>, f64) {
    errs.get(l.output).and_then(|m| m.entries.iter().find(|x| x.0 == l.quantity)).map_or((None, 0.0), |x| (Some(x.1), x.2))
}
/// LIMIT-M4 (item 3): the chosen candidate's N, the selection's own way and the product's, with the three looks that
/// set the product's (printed at the choice; the measurement's reader).
fn need_diag(spreads: &need::Spreads, looks: &[Look], errs: &[ModelErrors], times: &[f64]) {
    let old = spreads.need(looks, &|l| l.read.most(CONFIDENCE));
    let new = spreads.need_product(looks, &|l| { let (a, ep) = booked(errs, l); a.unwrap_or_else(|| far_end(&l.read)) + ep });
    let mut per: Vec<(f64, String)> = looks
        .iter()
        .map(|l| {
            let (a, ep) = booked(errs, l);
            let aa = a.unwrap_or_else(|| far_end(&l.read)) + ep;
            let (s, n2) = spreads.look_need(l, aa, CONFIDENCE);
            let (_, n_old) = spreads.look_need(l, l.read.most(CONFIDENCE), CONFIDENCE);
            (n2, format!("{:?}@{} t {:.1}: x {:.3e} se {:.2e} most(2) {:.3e} booked A {:.3e} e_path {:.2e} sigma {:.3e}: need(z=2) old {:.0} with booked A {:.0}", l.quantity, l.output, times.get(l.output).copied().unwrap_or(f64::NAN), l.read.x, l.read.se, l.read.most(CONFIDENCE), a.unwrap_or(f64::NAN), ep, s.unwrap_or(f64::NAN), n_old, n2))
        })
        .collect();
    per.sort_by(|a, b| b.0.total_cmp(&a.0));
    eprintln!("M4NEED chosen: N the selection's own {old:.1}, the product's way (booked A + e_path, t at nu_N) {new:.1}; top looks: {}", per.iter().take(3).map(|x| x.1.clone()).collect::<Vec<_>>().join(" | "));
}
/// LIMIT-G round 7: the paths the family's verdict needs to show every look within, on the same quantile it reads --
/// per look not yet within, n' with max(x, 0) + t(ν')·SE·√(n/n') = target, ν' = (ν + 1)·n'/n − 1 (fixed point);
/// none where a look's |x| alone reaches its target or the estimate is no number. The largest over the looks.
/// LIMIT-M4 (ZLC_M4NEAR): the doubling's go and its step. Go: the paths on the saving's supposition (`family_near`)
/// cost less than the saving. Step: from the reading itself (room target − x, the H §20.3 estimate), 2n where it gives
/// none or more -- the best case decides whether, the reading how far. Returns (the go's paths, the step).
fn doubling(n: usize, reads: &[Read], targets: &[f64], extra: &dyn Fn(f64) -> f64, saving: f64) -> (Option<f64>, Option<usize>) {
    let go = paths_for_family(n, reads, targets);
    if !go.is_some_and(|x| x.is_finite() && extra(x) < saving) {
        return (go, None);
    }
    let step = paths_at_read(n, reads, targets);
    (go, Some(match step {
        Some(x) if x.is_finite() && x < 2.0 * n as f64 => (x.ceil() as usize).max(n + 1),
        _ => 2 * n,
    }))
}
/// H §20.3's estimate on the reading itself (room target − max(x, 0)); none where a look's x reaches its target.
fn paths_at_read(n: usize, reads: &[Read], targets: &[f64]) -> Option<f64> {
    let mut most: f64 = n as f64;
    for (r, &b) in reads.iter().zip(targets) {
        if far_end(r) <= b {
            continue;
        }
        let room = b - r.x.max(0.0);
        if room <= 0.0 || !r.se.is_finite() {
            return None;
        }
        let mut np = n as f64 * (within_q(r.nu) * r.se / room).powi(2);
        for _ in 0..20 {
            let nu2 = ((r.nu + 1.0) * np / n as f64 - 1.0).max(1.0).ceil();
            np = n as f64 * (within_q(nu2) * r.se / room).powi(2);
        }
        if !np.is_finite() {
            return None;
        }
        most = most.max(np);
    }
    Some(most)
}
fn paths_for_family(n: usize, reads: &[Read], targets: &[f64]) -> Option<f64> {
    let mut most: f64 = n as f64;
    for (r, &b) in reads.iter().zip(targets) {
        if far_end(r) <= b {
            continue;
        }
        // LIMIT-M3 (A, ZLC_M3DECIDE): the paths that decide the look, either way -- a read past its target is decided
        // where its near end clears the target (room x - b), as one short of it where its far end does (b - x); not
        // "never" (U3 then booked a pending nominee at its far end on a read a few se past its target).
        // LIMIT-M4 (ZLC_M4NEAR): on the supposition the saving is priced on (W low: every look at its near end, the
        // W's quantile), the paths that bring the look within there -- the cost and the saving of one comparison
        // under one supposition (U1); a read on its target is no longer "infinitely many".
        let room = if crate::study::m4near() { b - family_near(r, reads.len()) } else if crate::study::m3decide() { (b - r.x.max(0.0)).abs() } else { b - r.x.max(0.0) };
        if room <= 0.0 || !r.se.is_finite() {
            return None;
        }
        let mut np = n as f64 * (within_q(r.nu) * r.se / room).powi(2);
        for _ in 0..20 {
            let nu2 = ((r.nu + 1.0) * np / n as f64 - 1.0).max(1.0).ceil();
            np = n as f64 * (within_q(nu2) * r.se / room).powi(2);
        }
        if !np.is_finite() {
            return None;
        }
        most = most.max(np);
    }
    Some(most)
}
/// The doubling's step from n_pass (spec §5): 2n, or n_pass rounded up where below 2n (at least n + 1); none where the
/// extra work is not less than the saving.
fn next_paths(n: usize, n_pass: f64, extra: &dyn Fn(f64) -> f64, saving: f64) -> Option<usize> {
    if !n_pass.is_finite() || extra(n_pass) >= saving {
        return None;
    }
    Some(if n_pass < 2.0 * n as f64 { (n_pass.ceil() as usize).max(n + 1) } else { 2 * n })
}

/// Whether e_nodes decides a verdict (spec 16 §11): the verdict with the looks' non-asymptotic e_nodes taken out
/// differs from the verdict with it.
fn decided_by_nodes(errors: &[ModelErrors], looks: &[Look], reads: &[Read], targets: &[f64], verdict: Judgement) -> bool {
    if looks.iter().all(|l| l.asymptotic || l.nodes == 0.0) {
        return false;
    }
    let less: Vec<Read> = looks
        .iter()
        .zip(reads)
        .map(|(l, r)| if l.asymptotic { *r } else { Read { x: r.x - l.nodes, ..*r } })
        .collect();
    judge(errors, &less, targets) != verdict
}

/// LIMIT-M7 (ZLC_M7MAPS): whether e_fold decides a verdict -- the verdict with every look's e_fold taken out differs
/// (the fold's U3 way out: one more map, as halving is e_nodes').
fn decided_by_fold(errors: &[ModelErrors], looks: &[Look], reads: &[Read], targets: &[f64], verdict: Judgement) -> bool {
    if looks.iter().all(|l| l.fold == 0.0) {
        return false;
    }
    let less: Vec<Read> = looks.iter().zip(reads).map(|(l, r)| Read { x: r.x - l.fold, ..*r }).collect();
    judge(errors, &less, targets) != verdict
}

/// LIMIT-Y4 research (ZLC_Y4=halve): `decided_by_nodes` over every look's node error, asymptotic or not.
fn decided_by_nodes_any(errors: &[ModelErrors], looks: &[Look], reads: &[Read], targets: &[f64], verdict: Judgement) -> bool {
    if looks.iter().all(|l| l.nodes == 0.0) {
        return false;
    }
    let less: Vec<Read> = looks.iter().zip(reads).map(|(l, r)| Read { x: r.x - l.nodes, ..*r }).collect();
    judge(errors, &less, targets) != verdict
}

/// LIMIT-M5 (ZLC_M5FLOW): the halvings that settle a verdict a node error decides -- the least k at which the verdict
/// with every asymptotic node error shrunk to 4^-k of itself (the registered order check's own premise, |a-b|/3: the
/// error goes as h^2) is the verdict with the node errors gone; a non-asymptotic one is not shrunk (no prediction). None
/// reaches it within `most`: one (the step the reading supports).
fn halvings_to_settle(errors: &[ModelErrors], looks: &[Look], reads: &[Read], most: usize) -> usize {
    let targets: Vec<f64> = looks.iter().map(|l| l.target).collect();
    let gone: Vec<Read> = looks.iter().zip(reads).map(|(l, r)| Read { x: r.x - l.nodes, ..*r }).collect();
    let gone = judge(errors, &gone, &targets);
    for k in 1..=most {
        let f = 1.0 - 0.25f64.powi(k as i32);
        let at: Vec<Read> = looks.iter().zip(reads).map(|(l, r)| if l.asymptotic { Read { x: r.x - l.nodes * f, ..*r } } else { *r }).collect();
        if judge(errors, &at, &targets) == gone {
            return k;
        }
    }
    1
}

/// The looks' reads and targets.
fn reads_of(looks: &[Look], with: Option<&[f64]>) -> (Vec<Read>, Vec<f64>) {
    let reads = looks
        .iter()
        .enumerate()
        .map(|(i, l)| Read { x: l.read.x + with.map_or(0.0, |e| e[i]), ..l.read })
        .collect();
    (reads, looks.iter().map(|l| l.target).collect())
}

/// e_path per look, from the errors' entries.
fn e_path_of(errors: &[ModelErrors], looks: &[Look]) -> Vec<f64> {
    looks
        .iter()
        .map(|l| errors[l.output].entries.iter().find(|e| e.0 == l.quantity).map_or(0.0, |e| e.2))
        .collect()
}

/// The terms of G (or of the chosen P, for the recheck) the second order reads: x and |A_T|/T_ref per output, from
/// model m's own temperature A (spec §2.5).
pub(crate) fn of_model(accounts: &Accounts, atom: &Atom, m: usize, times: &[f64], floors: &Floors) -> OfG {
    let x = relative_scattering(accounts, atom, m);
    let (first, _) = errors(accounts, m, times, &OfG { x, relative_t: Vec::new(), floors: *floors });
    let t_ref = errors::walked_temperature(accounts, times);
    let relative_t = first
        .iter()
        .zip(&t_ref)
        .map(|(e, &t)| {
            let a = e.entries.iter().find(|x| x.0 == Quantity::Temperature).map_or(0.0, |x| x.1);
            if t > 0.0 {
                a / t
            } else {
                0.0
            }
        })
        .collect();
    OfG { x, relative_t, floors: *floors }
}

/// A complete candidate's work W (spec §3): the trajectories its looks need (`need::Spreads::need`, real
/// trajectories by the scout's per-trajectory spreads) times its work per trajectory over the run.
fn work_of(spreads: &need::Spreads, looks: &[Look], errs: &[ModelErrors], per_trajectory: f64, low: bool) -> f64 {
    // LIMIT-M4 (item 3, ZLC_M4NEED): W with the product's N (U1): A the model error the product books (the entry's A
    // with its e_path), its near end the look's near end at the same quantile with the same e_path; the quantile the
    // product's interval reads (`need_product`).
    if crate::study::m4need() {
        return spreads.need_product(looks, &|l| {
            let (a, ep) = booked(errs, l);
            if low { near_end(&l.read) + ep } else { a.unwrap_or_else(|| far_end(&l.read)) + ep }
        }) * per_trajectory;
    }
    let q = CONFIDENCE;
    spreads.need(looks, &|l| if low { l.read.least(q) } else { l.read.most(q) }) * per_trajectory
}

/// What a share u of states no step is taken from books on a look at output k (the prototype's `unresolved`, impl-s
/// solve.rs l.3017–3024, "booked whole", # The unresolved atoms): on what is shown -- the rows and the loss -- the share
/// itself; on T the bound set's move of it, `shown_at[k].moved(runaway, &context.fixed.escape)`: the share-move bound
/// (`Estimate::moved`) per lab axis at the bound set's K_max (`kinetic_bound`, solve.rs l.1354–1362) and the held
/// atoms' mean motion on the axis's window at that output (estimate.rs `Motion::mean_speed`, l.996: "the window's rms
/// of the held atoms' mean velocity", here `Outputs::path` of the scout's own estimate, `path`), the axes' mean;
/// unbounded where no atom is held there (estimate.rs l.997: "unbounded where w is more and T is not read"). Nothing
/// on the push and the mean velocity.
fn unstepped(quantity: Quantity, share: f64, kinetic_max: f64, path: [Option<f64>; 3]) -> f64 {
    match quantity {
        Quantity::Row(_) | Quantity::Loss => share,
        Quantity::Temperature if share == 0.0 => 0.0,
        Quantity::Temperature => match path {
            [Some(x), Some(y), Some(z)] => [x, y, z].iter().map(|&m| motion_stats::Estimate::moved(share, kinetic_max, m)).sum::<f64>() / 3.0,
            _ => f64::INFINITY,
        },
        Quantity::Push(_) | Quantity::Velocity(_) => 0.0,
    }
}

/// The output times read: every reading time of the scout's first full run.
fn times_of(runs: &[(Trajectory, Outcome)]) -> Vec<f64> {
    runs.iter().map(|(_, o)| o.readings.iter().map(|r| r.t).collect::<Vec<f64>>()).max_by_key(|t| t.len()).unwrap_or_default()
}

/// The choice of P (spec §4; judgement "选哪个 P"). Owner: "完整、W、选择、缓存" (the cache by the request without
/// its times is the caller's, motion-solve's, which holds the request). Precondition: `scouted` on the chain's model;
/// `build` makes a candidate's `Model`; `top_up` runs more G trajectories. Guarantee: P the complete candidate of
/// least W, or the chain's top; the record complete. `exclude` the models neither nominated nor judged (a recheck
/// that failed, `17_select.md` §6: motion-solve selects again with the failed P excluded). Work: the paths', the
/// conversions' and the short scouts', counted.
pub fn select(
    scouted: &mut Scouted,
    chain: &Chain,
    exclude: &[Retained],
    build: &(dyn Fn(&Retained) -> Result<Model, String> + Sync),
    top_up: &mut dyn TopUp,
    walks: &mut dyn Walks,
    floors: &Floors,
) -> Result<(Choice, Work), String> {
    crate::study::yt("select begin");
    let _gsel = motion_core::kt::enter(motion_core::kt::SELECT);
    let mut work = Work::default();
    // LIMIT-B: a ballast of live heap blocks (count x bytes), held through the selection.
    let __ballast: Vec<Vec<u8>> = match std::env::var("ZLC_BALLAST").ok() {
        Some(v) => {
            let (n, b) = v.split_once('x').map(|(a, b)| (a.parse::<usize>().unwrap_or(0), b.parse::<usize>().unwrap_or(0))).unwrap_or((0, 0));
            let out: Vec<Vec<u8>> = (0..n).map(|i| vec![(i % 251) as u8; b]).collect();
            eprintln!("BALLAST {n} x {b} bytes held");
            out
        }
        None => Vec::new(),
    };
    let top = chain.models.last().cloned().ok_or("an empty chain")?;
    let _gm = motion_core::kt::enter(motion_core::kt::MODEL);
    // LIMIT-K round 8 (ZLC_K8BUILD): the two models built side by side.
    let (reference, scout_model) = if k8_build() {
        let (r, g) = rayon::join(|| build(&top), || build(&scouted.p));
        (r?, g?)
    } else {
        (build(&top)?, build(&scouted.p)?)
    };
    drop(_gm);
    let atom = reference.atom().clone();
    // LIMIT-Y4 research (ZLC_Y4LEVELS): the nomination's units as whole hyperfine levels (the clusters of one line and
    // one F merged), against the registered clusters.
    let atom = if std::env::var("ZLC_Y4LEVELS").is_ok() {
        let mut a = (*atom).clone();
        let mut merged: Vec<motion_atom::Cluster> = Vec::new();
        for c in a.clusters.iter() {
            let key = |s: usize| (a.states[s].manifold, a.states[s].f);
            match merged.iter_mut().find(|m| key(m.states[0]) == key(c.states[0])) {
                Some(m) => {
                    m.states.extend(c.states.iter().copied());
                    m.states.sort_unstable();
                }
                None => merged.push(c.clone()),
            }
        }
        eprintln!("Y4LEVELS {} clusters -> {} levels", a.clusters.len(), merged.len());
        a.clusters = merged;
        std::sync::Arc::new(a)
    } else {
        atom
    };
    let times = times_of(&scouted.runs);
    // K_max of the bound set (the share-move bound's), the prototype's `kinetic_bound` (impl-s solve.rs l.1354–1362):
    // "a held atom's loss energy is at most the escape value, so its kinetic energy is at most −V_prep(r; p), at most
    // the prepared potential's deepest over every place and every ground population p -- V is the ground states'
    // wells' convex sum, each the tweezer's intensity, largest at its focus, times its coefficient --: the deepest
    // ground state's well at the focus, the trap's depth U₀". Here the escape value less that well (the prototype's
    // escape is zero).
    let kinetic_max = {
        let depths = reference.depths();
        let (wells, w) = reference.scene().trap_potential(&depths, &[0.0; 3]);
        work += w;
        let (loss, w) = reference.scene().loss_energy(&depths, &[0.0; 3], &[0.0; 3], &[1.0 / motion_atom::GROUND as f64; motion_atom::GROUND]);
        work += w;
        let bottom = wells.iter().map(|q| q.value).fold(f64::INFINITY, f64::min);
        (loss.escape - bottom).max(0.0)
    };
    // The scout's per-trajectory spreads at the outputs: the looks' real trajectory counts (`need`).
    let spreads = need::Spreads::of(&scouted.runs, &times, reference.scene().hbar_over_mass());
    let run_length = times.iter().copied().fold(0.0, f64::max);
    // τ₀: the longest τ_mem over the walks' own starts (the prototype's, impl-s solve.rs l.2916–2918: `paths::memory`
    // at each trail's first checkpoint, the largest), L = min(T, 5τ_mem): the trajectories' start states, not their
    // first reading, whose time is the user's first output. Infinite where no start separates.
    crate::study::yt("models built");
    if crate::study::y5("split") {
        for (name, m) in [("G", &scout_model), ("reference", &reference)] {
            let s = m.split();
            eprintln!("Y5 split {name} ({} states): split {} parts {:?} least gap {:?} least kappa ratio {:.3e} remainder {:.3e} folded {:?}", m.retained().states.len(), s.split, s.parts, s.record.least_gap, s.record.least_ratio, s.record.remainder, s.folded);
        }
    }
    let (mut memory, w) = starts_memory(&reference, &scouted.runs);
    work += w;
    // LIMIT-M3 (decision 3, ZLC_M3LATE): the reference's own longest τ_mem (its starts', then its walked nodes'): the
    // run's end's start T − 5·it, the same for every candidate.
    let mut ref_memory = memory;
    crate::study::yt("tau0");
    let mut length = length_of(memory, run_length);
    motion_core::trace::line("select", || format!("τ₀ {memory:.3} µs over {} starts, L {length:.1} µs, run {run_length:.1} µs", scouted.runs.len()));
    let mut counts: Vec<(String, String)> = vec![("tau0_us".into(), format!("{memory:.4}"))];
    // τ₀: the windows' grid is anchored at it (spec §9.1).
    let anchor = if memory.is_finite() { memory } else { 0.0 };
    let mut n = std::env::var("ZLC_PATHS_N").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(WALKS);
    let mut halvings = 0;
    // LIMIT-M5 (ZLC_M5FLOW): the work walked so far at this spacing and order (every round's reference, G and
    // candidates' walks since the walks were last let go) and the second order's would-be count on those nodes: the one
    // base every way out is priced on (halving walks it all again at h/2^k, the order at the same h with the second
    // order, a doubling only the new paths -- what the walks kept make true).
    let m5 = crate::study::m5flow();
    let (mut at_h, mut at_would) = (0.0f64, 0.0f64);
    let mut spacing: Option<(f64, usize)> = None;
    // LIMIT-M6 (ZLC_M6NEST): the spacing the kept nodes were last walked at.
    let mut m6_spacing: Option<f64> = None;
    // The reference's and G's walks kept from round to round while the node spacing stands (spec §6: L grown by a
    // candidate's τ_mem, more paths), and the walk of a candidate whose τ_mem grew L: what was walked is not walked
    // again. Let go where h is halved.
    let mut kept: Option<(f64, paths::Kept, paths::Kept)> = None;
    let mut kept_candidates: Vec<(Retained, f64, paths::Kept)> = Vec::new();
    // LIMIT-G round 9 (ZLC_TOTAL): the last round's least-W complete candidate, walked first in the next.
    let mut prev_best: Option<Retained> = None;
    // LIMIT-G round 9 (ZLC_TOTAL): the candidates booked at their far end (not worth doubling for), with the paths
    // their verdict needed (none: their estimate itself past the target): the booking stands while fewer paths.
    let mut booked: Vec<(Retained, Option<f64>)> = Vec::new();
    // LIMIT-M2 (item 5, ZLC_M2KEEP): kept from round to round (each a function of the nominee alone, not of h, L or the
    // paths -- the draws are of the scout's states, measured equal round to round): the nominees' models, and the
    // price draws by (states, draws) -> (price, se, share); a kept draw costs no work.
    let m2keep = crate::study::m2keep();
    let keep_models: std::cell::RefCell<Vec<(Retained, Model)>> = std::cell::RefCell::new(Vec::new());
    let keep_draws: std::cell::RefCell<Vec<(Retained, usize, (f64, f64, f64))>> = std::cell::RefCell::new(Vec::new());
    let draw = |walks: &mut dyn Walks, model: &Model, k: usize| -> Result<(f64, f64, f64, Work), String> {
        if m2keep {
            if let Some((_, _, x)) = keep_draws.borrow().iter().find(|(p, kk, _)| p == model.retained() && *kk == k) {
                return Ok((x.0, x.1, x.2, Work::default()));
            }
        }
        let r = walks.sample_cost(model, k)?;
        if m2keep {
            keep_draws.borrow_mut().push((model.retained().clone(), k, (r.0, r.1, r.2)));
        }
        Ok(r)
    };
    let draw_many = |walks: &mut dyn Walks, models: &[&Model], k: usize| -> Result<Vec<Result<(f64, f64, f64, Work), String>>, String> {
        if !m2keep {
            return walks.sample_cost_many(models, k);
        }
        let held: Vec<Option<(f64, f64, f64)>> = models.iter().map(|m| keep_draws.borrow().iter().find(|(p, kk, _)| p == m.retained() && *kk == k).map(|x| x.2)).collect();
        let todo: Vec<&Model> = models.iter().zip(&held).filter(|(_, h)| h.is_none()).map(|(m, _)| *m).collect();
        let mut fresh = if todo.is_empty() { Vec::new() } else { walks.sample_cost_many(&todo, k)? }.into_iter();
        let mut out = Vec::with_capacity(models.len());
        for (m, h) in models.iter().zip(held) {
            match h {
                Some(x) => out.push(Ok((x.0, x.1, x.2, Work::default()))),
                None => {
                    let r = fresh.next().expect("drawn");
                    if let Ok(r) = &r {
                        keep_draws.borrow_mut().push((m.retained().clone(), k, (r.0, r.1, r.2)));
                    }
                    out.push(r);
                }
            }
        }
        Ok(out)
    };
    loop {
        if scouted.runs.len() < n {
            work += top_up.top_up(scouted, n - scouted.runs.len())?;
        }
        if std::env::var("ZLC_TRESP").is_ok() {
            // LIMIT-G round 11: the response's ensemble -- the scout's runs, topped up on a copy (the paths' draw
            // unchanged) to ZLC_TRESP_N walks at τ*_G; once, kept while it holds at least that many.
            let want: usize = std::env::var("ZLC_TRESP_N").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
            if want > scouted.runs.len() {
                if crate::convert::response::size() < want {
                    let begun = std::time::Instant::now();
                    let mut copy = scouted.clone();
                    let more = want - copy.runs.len();
                    work += top_up.top_up(&mut copy, more)?;
                    crate::convert::response::set(strata::ensemble(&copy.runs, &scout_model));
                    eprintln!("DIAGTRESP ensemble topped up to {} walks in {:.1} s", copy.runs.len(), begun.elapsed().as_secs_f64());
                }
            } else {
                crate::convert::response::set(strata::ensemble(&scouted.runs, &scout_model));
            }
        }
        // The start segments first (spec §9.1 先后), at the node spacing and the sub-steps the probe sets once (spec 16
        // §11; the prototype's `spacing`).
        let read_from = if memory.is_finite() { memory } else { 0.0 };
        let drawn = strata::draw(&scouted.runs, &scout_model, &*walks, n, length, run_length, anchor, read_from, scouted.tau)?;
        if spacing.is_none() {
            if let Some(h) = std::env::var("ZLC_FORCE_H").ok().and_then(|v| v.parse::<f64>().ok()) {
                spacing = Some((h, std::env::var("ZLC_FORCE_SUB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1)));
                eprintln!("FORCED h {h}");
            } else if std::env::var("ZLC_M6NOPROBE").is_ok() {
                // LIMIT-M6 (research, ZLC_M6NOPROBE; B, LIMIT_M6 §5): no probe -- the verdict's own rounds from the
                // probe's first level (the coarsest spacing with eight nodes on the start segment's span), first order,
                // one sub-step; the verdict's reads halve it (the node error's rule, k at once) and raise the order.
                let step = scouted.tau;
                let reach = |p: &crate::paths::Path| p.nodes.last().map_or(0.0, |n| n.0);
                let span = drawn.set.paths.iter().filter(|p| !p.late).map(reach).fold(0.0f64, f64::max).min(drawn.memory.max(step));
                let mut h = step;
                while 2.0 * h * 8.0 <= span {
                    h *= 2.0;
                }
                motion_core::trace::line("select", || format!("M6 no probe: the rounds from h {h:.4} µs (span {span:.2} µs)"));
                spacing = Some((h, 1));
            } else {
            crate::study::yt("drawn");
            let (h, sub, w) = probe_spacing(scouted, &reference, &scout_model, &*walks, &drawn, build, &atom)?;
            crate::study::yt("probe done");
            work += w;
            spacing = Some((h, sub));
            }
        }
        let (h, sub) = spacing.expect("probed");
        // LIMIT-M3 (decision 2): the second order's would-be count from this round's walks on (the probe's not).
        let _ = crate::selk::kernel::ord2_would_take();
        let noded = |p: &crate::paths::Paths| -> Result<crate::paths::Paths, String> {
            let __t = std::time::Instant::now();
            // LIMIT-Y4 (ZLC_Y4=noref): a halved round's nodes by the lattice at h/2^k at once (its replays batched as the
            // first round's), not by one replay a midpoint.
            let noref = crate::study::y4("noref");
            let mut p = strata::at_spacing(p, &scouted.runs, &*walks, if noref { h * 0.5f64.powi(halvings) } else { h }, sub)?;
            for _ in 0..if noref { 0 } else { halvings } {
                p = strata::refine(&p, &scouted.runs, &*walks)?;
            }
            if let Some(k) = std::env::var("ZLC_NODES").ok().and_then(|v| v.parse::<usize>().ok()) {
                for q in p.set.paths.iter_mut() {
                    q.nodes.truncate(k);
                }
            }
            // LIMIT-Z research (ZLC_RANDPATH): the nodes by random polylines in the bound region.
            if crate::study_randpath::active() {
                crate::study_randpath::replace(&mut p, &scout_model, &scouted.runs)?;
            }
            if std::env::var("ZLC_RPDUMP").is_ok() && std::env::var("ZLC_RP_RATES").is_ok() {
                crate::study_randpath::dump_rates(&p, &reference, "ref");
                crate::study_randpath::dump_rates(&p, &scout_model, "g");
            }
            if crate::study::diag() {
                eprintln!("DIAGNODED {} paths, {} nodes, replays {:.2} s", p.set.paths.len(), p.set.paths.iter().map(|q| q.nodes.len()).sum::<usize>(), __t.elapsed().as_secs_f64());
            }
            Ok(p)
        };
        let mut paths = noded(&drawn)?;
        // LIMIT-M6 (ZLC_M6NEST): a new spacing: the kept nodes no walk at it reads let go.
        if crate::selk::scanp::m6nest() && m6_spacing != Some(paths.spacing) {
            m6_spacing = Some(paths.spacing);
            let (kept_n, bytes) = crate::selk::scanp::nest_epoch();
            motion_core::trace::line("select", || format!("M6 nest: spacing {:.4} µs, {kept_n} nodes kept ({:.1} MB)", paths.spacing, bytes as f64 / 1048576.0));
        }
        crate::selk::dump_paths(&paths, "first");
        crate::study::yt("noded first");
        // The reference and G walked side by side (the prototype's `rayon::join`, impl-s select.rs l.764), the
        // reference's paths handed to the pool first (round 17), kept for the extensions.
        let (ref_before, g_before) = match kept.take() {
            Some((at, r, g)) if at == paths.spacing => (Some(r), Some(g)),
            _ => {
                (at_h, at_would) = (0.0, 0.0);
                kept_candidates.clear();
                (None, None)
            }
        };
        let begun = std::time::Instant::now();
        crate::study::begin();
        let (r, g) = two(paths::walk_kept_many(&paths, &reference, vec![(&reference, true, ref_before), (&scout_model, false, g_before)]));
        let ((mut ref_walk, mut ref_kept, w1), (mut g_walk, mut g_kept, w2)) = (r?, g?);
        work += w1 + w2;
        trace_walk("first", &paths, (w1, w2), begun, &mut counts);
        crate::study::yt("walk first");
        let (mut first, w) = paths::combine(&paths, &[&reference, &scout_model], vec![ref_walk.clone(), g_walk.clone()])?;
        work += w;
        ref_memory = ref_memory.max(first.memories[0]);
        crate::study::yt("combine first");
        // h halved first where it is too coarse on some path (spec 16 §11 before §7.4). Its least is set by the h/2h
        // accounts alone: the path nodes are the walks' states replayed (`Walks::state_at`) at any time, so the walks'
        // own step bounds nothing; only the run's time round-off does.
        let halvable = 0.5 * paths.spacing > motion_core::units::rounding(1) * run_length;
        // LIMIT-Y5 research (ZLC_Y5HALVE=n): h halved n times here, a second round with nothing between.
        let y5_force = std::env::var("ZLC_Y5HALVE").ok().and_then(|v| v.parse::<i32>().ok()).is_some_and(|n| halvings < n);
        if (first.coarse || y5_force) && halvable && !crate::study::y6("nocoarse") {
            halvings += 1;
            motion_core::trace::line("select", || format!("h halved: too coarse on a path (halvings {halvings})"));
            continue;
        }
        // The start segments extended where the longest τ_mem asks (spec §6): along their walks, nothing walked
        // again but the old last nodes and the variants' last stretches; the windows' grid as it stood, more after it.
        let mut coarse = false;
        while length_of(first.memory, run_length) > length {
            memory = first.memory;
            length = length_of(memory, run_length);
            paths = noded(&strata::draw(&scouted.runs, &scout_model, &*walks, n, length, run_length, anchor, memory, scouted.tau)?)?;
            crate::study::yt("noded extend");
            let begun = std::time::Instant::now();
        crate::study::begin();
            let (r, g) = two(paths::walk_kept_many(&paths, &reference, vec![(&reference, true, Some(ref_kept)), (&scout_model, false, Some(g_kept))]));
            let ((rw, rk, w1), (gw, gk, w2)) = (r?, g?);
            (ref_walk, ref_kept, g_walk, g_kept) = (rw, rk, gw, gk);
            work += w1 + w2;
            trace_walk("extend", &paths, (w1, w2), begun, &mut counts);
            crate::study::yt("walk extend");
            let (f, w) = paths::combine(&paths, &[&reference, &scout_model], vec![ref_walk.clone(), g_walk.clone()])?;
            work += w;
            crate::study::yt("combine extend");
            first = f;
            ref_memory = ref_memory.max(first.memories[0]);
            coarse = first.coarse;
            if coarse {
                break;
            }
        }
        if coarse && halvable {
            halvings += 1;
            continue;
        }
        // Then the run's ends, once, at the final L (spec §9.1 先后): from each walk's replay at T − L.
        let late_wanted = if std::env::var("ZLC_AUTOLATE").as_deref() == Ok("read") {
            // LIMIT-G round 6: against the account on the read itself -- G's temperature read's change from the start
            // segment's state distribution to the run's end's, with its se and the unsampled energies' bound, within the
            // temperature's allowance at the end; the held share as before.
            let hist = strata::histories(&scouted.runs, &scout_model);
            let (dt, se, out) = crate::convert::end_change(&first, &hist, memory, length, run_length);
            let t_end = errors::walked_temperature(&first, &[run_length]).first().copied().unwrap_or(0.0);
            let allowed = (motion_core::units::TEMPERATURE_TARGET * t_end).hypot(floors.t_sc);
            let held = still_changing_held(&scouted.runs, length, run_length);
            // LIMIT-G round 7 (ZLC_UNIFIED): the family's one quantile here too, t at the walks' ν.
            let q_end = if unified() { within_q((hist.len().max(2) - 1) as f64) } else { CONFIDENCE };
            let changing = dt.abs() + q_end * se + out > allowed || held;
            // LIMIT-Y4 (ZLC_Y4=late): the rows' leg -- their predicted change booked where the run's end is not walked;
            // walked where that booking turns G's verdict (the node error's rule).
            let changing = if crate::study::y4("late") {
                let ch = crate::convert::end_change_rows(&first, &hist, memory, length, run_length, q_end);
                let (top, at) = ch.iter().enumerate().fold((0.0f64, 0), |m, (j, &x)| if x > m.0 { (x, j) } else { m });
                *crate::study::LATE_ROWS.lock().unwrap() = Some((run_length - length, ch));
                let decides = if changing {
                    None
                } else {
                    let g_reads = |with: bool| -> Judgement {
                        let saved = crate::study::LATE_ROWS.lock().unwrap().clone();
                        if !with {
                            *crate::study::LATE_ROWS.lock().unwrap() = None;
                        }
                        let og = of_model(&first, &atom, 1, &times, floors);
                        let (errs, mut looks) = errors(&first, 1, &times, &og);
                        *crate::study::LATE_ROWS.lock().unwrap() = saved;
                        if std::env::var("ZLC_YNOT").is_ok() {
                            looks.retain(|l| l.quantity != Quantity::Temperature);
                        }
                        let e_path = if std::env::var("ZLC_NOEPATH").is_ok() { vec![0.0; looks.len()] } else { e_path_of(&errs, &looks) };
                        let (reads, targets) = reads_of(&looks, Some(&e_path));
                        judge(&errs, &reads, &targets)
                    };
                    let (a, b) = (g_reads(false), g_reads(true));
                    Some((a, b))
                };
                eprintln!("Y4 run's end, the rows' leg: predicted change at most {top:.4e} (row {at}, {:.3} of the target); G's verdict without / with it booked {:?}", top / motion_core::units::POPULATION_TARGET, decides);
                changing || decides.is_some_and(|(a, b)| a != b)
            } else {
                changing
            };
            motion_core::trace::line("select", || format!("run's end by the read: G's temperature change {dt:.3e} ± {se:.3e} µK, unsampled energies {out:.3e} µK, against {allowed:.3e} µK (T {t_end:.2} µK); held share changing {held}: {}", if changing { "the run's end walked" } else { "no run's-end segment" }));
            crate::study::yt("run's end read");
            changing
        } else if std::env::var("ZLC_AUTOLATE").is_ok() { still_changing(&scouted.runs, reference.scene().hbar_over_mass(), length, run_length) } else { true };
        if run_length > 2.0 * length && std::env::var("ZLC_NOLATE").is_err() && late_wanted {
            let late = strata::with_late(&strata::draw(&scouted.runs, &scout_model, &*walks, n, length, run_length, anchor, memory, scouted.tau)?, &scouted.runs, &scout_model, &*walks, anchor, memory, strata::m3late().then(|| length_of(ref_memory, run_length)))?;
            if strata::m3late() {
                motion_core::trace::line("select", || format!("run's end from the reference's τ_mem {ref_memory:.3} µs: T − {:.3} µs (L {length:.3} µs)", length_of(ref_memory, run_length)));
            }
            let late_only = crate::paths::Paths { set: crate::paths::PathSet { paths: late.set.paths.iter().filter(|p| p.late).cloned().collect() }, ..late.clone() };
            let late_noded = noded(&late_only)?;
            paths.set.paths.extend(late_noded.set.paths);
            paths.late = late.late;
            strata::windows(&mut paths, anchor, memory);
            let begun = std::time::Instant::now();
        crate::study::begin();
            let (r, g) = two(paths::walk_kept_many(&paths, &reference, vec![(&reference, true, Some(ref_kept)), (&scout_model, false, Some(g_kept))]));
            let ((rw, rk, w1), (gw, gk, w2)) = (r?, g?);
            (ref_walk, ref_kept, g_walk, g_kept) = (rw, rk, gw, gk);
            work += w1 + w2;
            trace_walk("late", &paths, (w1, w2), begun, &mut counts);
            let (f, w) = paths::combine(&paths, &[&reference, &scout_model], vec![ref_walk.clone(), g_walk.clone()])?;
            work += w;
            first = f;
            if first.coarse && halvable {
                halvings += 1;
                continue;
            }
        }
        kept = Some((paths.spacing, ref_kept, g_kept));
        // A candidate whose τ_mem asks a longer L stops the round (spec §6, §9.1 先后): its walk kept, the start
        // segments extended, the run's ends walked again from the new T − L, the nominations judged again.
        let longer: std::cell::Cell<Option<f64>> = std::cell::Cell::new(None);
        let stash: std::cell::RefCell<Vec<(Retained, f64, paths::Kept)>> = std::cell::RefCell::new(std::mem::take(&mut kept_candidates));
        // The nominations above the scouted model, the excluded taken out (spec §1, §4).
        let nominations: Vec<Candidate> = nominate(&first, &atom)
            .into_iter()
            .filter(|c| scouted.p.states.iter().all(|s| c.p.states.contains(s)))
            .filter(|c| !exclude.contains(&c.p))
            // LIMIT-H research: ZLC_ONLY="25,31" judges G and the one candidate of G's states plus these alone.
            .filter(|c| match std::env::var("ZLC_CHAIN") {
                // LIMIT-G round 7 research: the chain fixed for a split selection (sets of states beside G's, ';' apart).
                Ok(v) => {
                    c.p == scouted.p
                        || v.split(';').any(|set| {
                            let extra: Vec<usize> = set.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                            c.p.states.len() == scouted.p.states.len() + extra.len() && extra.iter().all(|e| c.p.states.contains(e))
                        })
                }
                Err(_) => true,
            })
            .filter(|c| match std::env::var("ZLC_ONLY") {
                Ok(v) => {
                    let extra: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                    c.p == scouted.p || (c.p.states.len() == scouted.p.states.len() + extra.len() && extra.iter().all(|e| c.p.states.contains(e)))
                }
                Err(_) => true,
            })
            .collect();
        crate::study::yt("nominated");
        let of_g = of_model(&first, &atom, 1, &times, floors);
        crate::study::yt("of_g");
        let g_work = g_walk.work().0.max(f64::MIN_POSITIVE);
        let per_us_t = scouted.work_per_us.0 * run_length;
        // One candidate walked and judged against the reference and G (its model index 2; G itself is model 1 of
        // `first`).
        // A nominee's model and its first-rung price against `cap` (`Walks::first_rung_cost`): the price a µs and the
        // share no step leaves, None past the cap.
        let priced = |c: &Candidate, cap: f64, walks: &mut dyn Walks, work: &mut Work| -> Result<(Model, Option<(f64, f64)>), String> {
            let __tb = std::time::Instant::now();
            let model = if c.p == scouted.p { scout_model.clone() } else { { let _gm = motion_core::kt::enter(motion_core::kt::MODEL); build(&c.p)? } };
            let __tb1 = __tb.elapsed().as_secs_f64();
            // LIMIT-G round 6 (ZLC_PRICE_G): a nominee above G priced as G (G's price and share, the cap kept): the price
            // decides no verdict, only the cheapest of the complete; the walks' work ratio prices the trajectories.
            static G_PRICE: std::sync::Mutex<Option<(f64, f64)>> = std::sync::Mutex::new(None);
            let lazy = std::env::var("ZLC_PRICE_G").is_ok() && c.p != scouted.p && G_PRICE.lock().unwrap().is_some();
            let __pr = if lazy {
                let (per_us, share) = G_PRICE.lock().unwrap().unwrap();
                if per_us < cap { Price::Below { per_us, share, work: Work::default() } } else { Price::Above { work: Work::default() } }
            } else {
                walks.first_rung_cost(&model, cap)?
            };
            if c.p == scouted.p {
                if let Price::Below { per_us, share, .. } = &__pr { *G_PRICE.lock().unwrap() = Some((*per_us, *share)); }
            }
            if std::env::var("ZLC_TIMES").is_ok() { eprintln!("TIMES candidate {} states build {:.2} s price {:.2} s", c.p.states.len(), __tb1, __tb.elapsed().as_secs_f64() - __tb1); }
            match __pr {
                Price::Below { per_us, share, work: w } => {
                    *work += w;
                    Ok((model, Some((per_us, share))))
                }
                Price::Above { work: w } => {
                    *work += w;
                    Ok((model, None))
                }
            }
        };
        // Priced with no cap (the scan to the first complete reads the share): past none is no price.
        let unbounded = |priced: Result<(Model, Option<(f64, f64)>), String>| -> Result<(Model, f64, f64), String> {
            match priced? {
                (model, Some((price, share))) => Ok((model, price, share)),
                (_, None) => Err("priced past no cap".to_string()),
            }
        };
        // LIMIT-G round 9 (ZLC_TOTAL): candidates walked together ahead of their judgement (one pool, the paths'
        // jobs of several models side by side), taken here by `assess`.
        let prewalked: std::cell::RefCell<Vec<(Retained, Result<(paths::ModelWalk, paths::Kept, Work), String>)>> = std::cell::RefCell::new(Vec::new());
        let assess = |c: &Candidate, model: Model, share: f64, work: &mut Work| -> Result<Assessed, String> {
            let (model, accounts, m, path_work) = if c.p == scouted.p {
                (model, first.clone(), 1, g_work)
            } else {
                let before = {
                    let mut st = stash.borrow_mut();
                    st.iter().position(|(p, at, _)| *p == c.p && *at == paths.spacing).map(|i| st.remove(i).2)
                };
                let __t0 = std::time::Instant::now();
                if crate::study::on() { crate::study::begin(); }
                if std::env::var("ZLC_PATHTIMES").is_ok() { crate::study::print_mem(&format!("before candidate {}", c.p.states.len())); }
                let pre = {
                    let mut pw = prewalked.borrow_mut();
                    pw.iter().position(|(p, _)| *p == c.p).map(|i| pw.remove(i).1)
                };
                let (cw, ck, w) = match pre {
                    Some(r) => r?,
                    None => paths::walk_kept(&paths, &model, false, &reference, before)?,
                };
                if crate::study::on() {
                    let nn: usize = paths.set.paths.iter().map(|p| p.nodes.len()).sum();
                    crate::study::dump(&format!("cand{}", c.p.states.len()), nn);
                }
                if std::env::var("ZLC_TIMES").is_ok() { eprintln!("TIMES candidate {} states walk {:.2} s, work {:.3e}; tables {} explicit {} point refusals {} split parts {} beats {} fold blocks {}", c.p.states.len(), __t0.elapsed().as_secs_f64(), w.0, model.tables().is_some(), model.is_explicit(), model.point_refusals(), model.split().part_count(), model.structure().beats.len(), model.fold_plan().blocks.len()); }
                *work += w;
                let path_work = cw.work().0;
                let __tc = std::time::Instant::now();
                let (accounts, w) =
                    paths::combine(&paths, &[&reference, &scout_model, &model], vec![ref_walk.clone(), g_walk.clone(), cw])?;
                if std::env::var("ZLC_TIMES").is_ok() { eprintln!("TIMES candidate {} states combine {:.2} s", c.p.states.len(), __tc.elapsed().as_secs_f64()); }
                *work += w;
                // Its τ_mem past L/5 (the reference's and G's are within): L grows, this walk kept to extend.
                let ltol = std::env::var("ZLC_LTOL").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0);
                if length_of(accounts.memory, run_length) > ltol * length {
                    motion_core::trace::line("select", || format!("candidate {} states: its τ_mem {:.3} µs lengthens L, the round again", c.p.states.len(), accounts.memory));
                    longer.set(Some(longer.get().map_or(accounts.memory, |m| m.max(accounts.memory))));
                    stash.borrow_mut().push((c.p.clone(), paths.spacing, ck));
                    return Err(LONGER.to_string());
                }
                (model, accounts, 2, path_work)
            };
            let __t1 = std::time::Instant::now();
            *crate::study::TAG.lock().unwrap() = c.p.states.len();
            crate::study::yt(&format!("assess {} before errors", c.p.states.len()));
            let (mut errs, mut looks) = errors(&accounts, m, &times, &of_g);
            crate::study::yt(&format!("assess {} errors", c.p.states.len()));
            if std::env::var("ZLC_TIMES").is_ok() { eprintln!("TIMES candidate {} states errors {:.2} s", c.p.states.len(), __t1.elapsed().as_secs_f64()); }
            // The share no step leaves, booked whole into the account and its reads (the prototype's `unresolved`).
            if share > 0.0 {
                for (k, e) in errs.iter_mut().enumerate() {
                    for (q, a, _) in e.entries.iter_mut() {
                        *a += unstepped(*q, share, kinetic_max, spreads.path(k));
                    }
                }
                for l in looks.iter_mut() {
                    l.read.x += unstepped(l.quantity, share, kinetic_max, spreads.path(l.output));
                }
            }
            // LIMIT-Y2 research (ZLC_YNOT): the temperature recorded, not judged -- its looks written (ZLC_YDUMP_T, full
            // precision: states, output, t, x, se, nodes, target) and then left out of the looks and the account (its
            // verdict moves past the pilot, another line's).
            if std::env::var("ZLC_YNOT").is_ok() {
                if let Ok(f) = std::env::var("ZLC_YDUMP_T") {
                    use std::io::Write as _;
                    let mut s = String::new();
                    for l in looks.iter().filter(|l| l.quantity == Quantity::Temperature) {
                        s += &format!("{}	{}	{:.6}	{:.17e}	{:.17e}	{:.17e}	{:.17e}
", c.p.states.len(), l.output, times[l.output], l.read.x, l.read.se, l.nodes, l.target);
                    }
                    if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(&f) { let _ = fh.write_all(s.as_bytes()); }
                }
                looks.retain(|l| l.quantity != Quantity::Temperature);
                for e in errs.iter_mut() {
                    e.entries.retain(|x| x.0 != Quantity::Temperature);
                }
            }
            let e_path = e_path_of(&errs, &looks);
            let e_path = if std::env::var("ZLC_NOEPATH").is_ok() { vec![0.0; e_path.len()] } else { e_path };
            let (reads, targets) = reads_of(&looks, Some(&e_path));
            if let Ok(f) = std::env::var("ZLC_YDUMP") {
                // LIMIT-Y: every look, full precision: states, quantity, output, t, x, se, nodes, target, the read with e_path.
                use std::io::Write as _;
                let mut s = String::new();
                let extra = crate::study::Y4_EXTRA.lock().unwrap().clone();
                for (i, l) in looks.iter().enumerate() {
                    let ex = extra.iter().find(|e| e.0 == l.quantity && e.1 == l.output).map_or(0.0, |e| e.2);
                    s += &format!("{}	{:?}	{}	{:.6}	{:.17e}	{:.17e}	{:.17e}	{:.17e}	{:.17e}	{:.17e}
", c.p.states.len(), l.quantity, l.output, times[l.output], l.read.x, l.read.se, l.nodes, l.target, reads[i].x, ex);
                }
                if let Ok(mut fh) = std::fs::OpenOptions::new().create(true).append(true).open(&f) { let _ = fh.write_all(s.as_bytes()); }
            }
            let verdict = judge(&errs, &reads, &targets);
            motion_core::trace::line("select", || {
                let t: Vec<String> = tightest(&looks, &reads, &targets).into_iter().map(|(a, b)| format!("{a} ({b})")).collect();
                format!("candidate {} states {:?}: {verdict:?}; tightest {}", c.p.states.len(), c.p.states, t.join("; "))
            });
            static JUDGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let __j = JUDGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if crate::study::diag() {
                let mut v: Vec<(f64, usize)> = reads.iter().zip(&targets).enumerate().map(|(i, (r, t))| (r.x / t, i)).collect();
                v.sort_by(|a, b| b.0.total_cmp(&a.0));
                for &(_, i) in v.iter().take(6) {
                    let l = &looks[i];
                    let q = motion_stats::student_t_quantile(l.read.nu, 0.5 * tail());
                    eprintln!("DIAGLOOK {:?}@{} t {:.1}: x {:.4e} (e_path {:.3e}) se {:.3e} nu {} target {:.4e} family-q {:.2} two-sided-q(conf) {:.2} looks {}", l.quantity, l.output, times[l.output], reads[i].x, e_path[i], l.read.se, l.read.nu, l.target, motion_stats::student_t_quantile(l.read.nu, 0.5 * tail() / looks.len() as f64), q, looks.len());
                }
            }
            if std::env::var("ZLC_EXIT_JUDGED").ok().and_then(|v| v.parse::<usize>().ok()).is_some_and(|n| __j >= n) {
                crate::study::print_cpu("exit"); eprintln!("EXIT after {__j} judged");
                std::process::exit(0);
            }
            if let Ok(wf) = std::env::var("ZLC_WLOOKS") {
                // LIMIT-G round 8 research: what a candidate's W reads -- per temperature look its scout spread, target
                // and read; the other looks' largest need at their own reads; to a file (stderr through the guard's
                // pipe costs ~10 ms a line).
                use std::io::Write as _;
                let mut out = String::new();
                let other = spreads.need(&looks.iter().filter(|l| l.quantity != Quantity::Temperature).copied().collect::<Vec<_>>(), &|l| l.read.most(CONFIDENCE));
                let other0 = spreads.need(&looks.iter().filter(|l| l.quantity != Quantity::Temperature).copied().collect::<Vec<_>>(), &|_| 0.0);
                out += &format!("WCAND {} states: per_trajectory {:.6e} per_us_t {:.6e} path_work {:.6e} g_work {:.6e} ref_work {:.6e} have {} need_most {:.6e} need_least {:.6e} need0 {:.6e} other_most {:.6e} other0 {:.6e}
", c.p.states.len(), per_us_t * path_work / g_work, per_us_t, path_work, g_work, ref_walk.work().0, scouted.runs.len(), spreads.need(&looks, &|l| l.read.most(CONFIDENCE)), spreads.need(&looks, &|l| l.read.least(CONFIDENCE)), spreads.need(&looks, &|_| 0.0), other, other0);
                for l in looks.iter().filter(|l| l.quantity == Quantity::Temperature) {
                    out += &format!("WLOOK {} states T@{} t {:.4}: target {:.6e} sigma {:.6e} x {:.6e} se {:.6e} nu {}
", c.p.states.len(), l.output, times[l.output], l.target, spreads.sigma(l).unwrap_or(f64::NAN), l.read.x, l.read.se, l.read.nu);
                }
                if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&wf) {
                    let _ = f.write_all(out.as_bytes());
                }
            }
            let nodes = decided_by_nodes(&errs, &looks, &reads, &targets, verdict);
            let nodes_any = decided_by_nodes_any(&errs, &looks, &reads, &targets, verdict);
            let fold = crate::selk::kernel::m7maps() && decided_by_fold(&errs, &looks, &reads, &targets, verdict);
            Ok(Assessed { model, errs, looks, verdict, nodes, path_work, per_trajectory: per_us_t * path_work / g_work, reads, nodes_any, fold })
        };
        // A nominee priced and assessed, a failure of either recorded.
        let mut g_price: Option<(f64, f64)> = None;
        // In the nomination's order to the first complete; an undecided one stops the scan for the doubling (spec §4
        // steps 1–2).
        let mut record: Vec<(Candidate, Judgement, Work)> = Vec::new();
        let mut failures: Vec<(Retained, String)> = Vec::new();
        // LIMIT-G round 9 research (ZLC_TOTAL): the selection by the whole cost -- selection, pilot and product in one
        // unit, the counted work. Every candidate priced at its own first rung on a draw of the walked states
        // (`Walks::sample_cost`); a candidate walked only where walking it costs less than the most it can save, W(the
        // one that would be chosen without it) - W(its own lower end); an undecided one booked as pending, its doubling
        // decided after the scan, against the one chosen without deciding it; the doubling's work per path the
        // judged walks' own (jw/n), the W's unit.
        let mut total_chosen: Option<(usize, Assessed, f64)> = None;
        if total() {
            let k_draw = std::env::var("ZLC_TOTAL_K").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(64);
            let scouts = scouted.runs.len();
            let t_price = std::time::Instant::now();
            // ZLC_TOTAL_SCALE: the formal runs priced at another step's cost (LIMIT-F's step prototype against this
            // code's step, measured per scene) -- the formal run's price, not the selection's walks.
            let scale = std::env::var("ZLC_TOTAL_SCALE").ok().and_then(|v| v.parse::<f64>().ok()).unwrap_or(1.0);
            // LIMIT-Y3 research (ZLC_Y3PRICE=lazyref): the reference priced only where a comparison reads its W -- no
            // candidate complete yet (H §20.4: the saving is against the one that would be chosen, the reference only
            // where none is).
            let y3 = std::env::var("ZLC_Y3PRICE").unwrap_or_default();
            let lazy_ref = y3.split(',').any(|x| x == "lazyref");
            let y3_batch = y3.split(',').any(|x| x == "batch");
            let mut batched = false;
            let mut ref_price: Option<(f64, f64, f64)> = None;
            // research/merge: the reference's trial price once drawn (scaled price, se, share), for the lazy reference
            // and for LIMIT-K's table (its nodes a step and its scene factor are the reference's trial's) alike.
            let ref_trial: std::cell::Cell<Option<(f64, f64, f64)>> = std::cell::Cell::new(None);
            // LIMIT-K round 8 (ZLC_K8PFAC): the table's one scene factor -- the reference's own trial price over its
            // table price; every tabled candidate's price times it (tilt2 out of sample: the table 35–53 % low, one
            // factor for the scene's step kind, LIMIT_K §49.3). Set when the reference's trial is drawn.
            let table_factor: std::cell::Cell<f64> = std::cell::Cell::new(1.0);
            let factor_from = |p_ref: f64| {
                if std::env::var("ZLC_K8PFAC").is_ok() && reference.is_explicit() {
                    let ns = f64::from_bits(motion_step::PRICED_NODES.load(std::sync::atomic::Ordering::Relaxed));
                    let tau = f64::from_bits(motion_step::PRICED_TAU.load(std::sync::atomic::Ordering::Relaxed));
                    let n = reference.layout().n as f64;
                    let s_ = reference.layout().beats.len() as f64;
                    let t_ref = ns * (2143.0 * n * n * n + 4596.0 * n * n * s_) / tau * scale;
                    let f = if t_ref > 0.0 && p_ref > 0.0 { p_ref / t_ref } else { 1.0 };
                    eprintln!("K8PFAC reference: trial {p_ref:.4e} /us, table {t_ref:.4e} /us: factor {f:.4}");
                    table_factor.set(f);
                }
            };
            if !lazy_ref {
                let (p_ref, se_ref, share_ref, w) = draw(&mut *walks, &reference, k_draw)?;
                ref_price = Some((p_ref * scale, se_ref * scale, share_ref));
                ref_trial.set(ref_price);
                factor_from(p_ref * scale);
                crate::study::yt("price reference");
                work += w;
            }
            let g_states = scouted.p.states.len();
            let top_states = top.states.len();
            // The walks' measured work by states (G, the reference, every walked candidate): a candidate's walk
            // estimated from the nearest measured on each side, linear in the states between.
            let mut walked_by: Vec<(usize, f64)> = vec![(g_states, g_work), (top_states, ref_walk.work().0)];
            let walk_estimate = |walked_by: &[(usize, f64)], s: usize| -> f64 {
                let lo = walked_by.iter().filter(|x| x.0 <= s).max_by_key(|x| x.0).copied().unwrap_or(walked_by[0]);
                let hi = walked_by.iter().filter(|x| x.0 >= s).min_by_key(|x| x.0).copied().unwrap_or(walked_by[1]);
                if hi.0 == lo.0 { lo.1 } else { lo.1 + (hi.1 - lo.1) * (s - lo.0) as f64 / (hi.0 - lo.0) as f64 }
            };
            let mut judged_work = ref_walk.work().0;
            let mut need0_looks: Vec<Look> = Vec::new();
            let mut w_ref = f64::INFINITY;
            let mut best: Option<(usize, Assessed, f64)> = None;
            let mut pending: Vec<(usize, Assessed, f64)> = Vec::new();
            let mut nodes_decide = false;
            // LIMIT-Y4 (ZLC_Y4=halve): per candidate whose verdict a node error decides, its states and W's lower end.
            let mut node_decided: Vec<(usize, f64)> = Vec::new();
            // LIMIT-M5: per node-decided candidate, the halvings that settle its verdict (`halvings_to_settle`).
            let mut node_k: Vec<usize> = Vec::new();
            // LIMIT-M7 (ZLC_M7MAPS): per candidate whose verdict e_fold decides, its states and W's lower end.
            let mut fold_decided: Vec<(usize, f64)> = Vec::new();
            let most_halvings = (1..=12).take_while(|j| 0.5f64.powi(*j) * paths.spacing > motion_core::units::rounding(1) * run_length).count();
            let mut prices: Vec<(usize, f64, f64)> = Vec::new();
            // The order: G (walked with the reference), then the last round's choice -- by the evidence the one most
            // likely complete at the least W --, then the chain's order.
            let mut order: Vec<usize> = (0..nominations.len()).collect();
            if let Some(pb) = &prev_best {
                if let Some(i) = nominations.iter().position(|c| &c.p == pb) {
                    if i > 0 {
                        order.retain(|&j| j != i);
                        order.insert(1, i);
                    }
                }
            }
            // Per nominee its model and price, made once (a look-ahead may make them first).
            let mut made: Vec<Option<(Model, f64, f64, f64)>> = (0..nominations.len()).map(|_| None).collect();
            // LIMIT-K round 8 (ZLC_K8BUILD): every nominee's model that the scan will price, built side by side on the
            // pool before it (each model's build is independent of the others and of the prices).
            let prebuilt: Vec<std::sync::Mutex<Option<Model>>> = if k8_build() {
                use rayon::prelude::*;
                let _gm = motion_core::kt::enter(motion_core::kt::MODEL);
                // LIMIT-M2 (ZLC_M2KEEP): a model an earlier round built, taken again.
                let held: Vec<Option<Model>> = nominations.iter().map(|c| if m2keep { keep_models.borrow().iter().find(|(p, _)| *p == c.p).map(|x| x.1.clone()) } else { None }).collect();
                let out: Vec<std::sync::Mutex<Option<Model>>> = nominations
                    .par_iter()
                    .zip(held)
                    .map(|(c, h)| {
                        let skip = c.p == top || c.p == scouted.p || booked.iter().any(|(q, _)| *q == c.p);
                        std::sync::Mutex::new(if skip { None } else if h.is_some() { h } else { build(&c.p).ok() })
                    })
                    .collect();
                if m2keep {
                    let mut km = keep_models.borrow_mut();
                    for (c, m) in nominations.iter().zip(&out) {
                        if let Some(m) = m.lock().unwrap().as_ref() {
                            if !km.iter().any(|(p, _)| *p == c.p) {
                                km.push((c.p.clone(), m.clone()));
                            }
                        }
                    }
                }
                out
            } else {
                Vec::new()
            };
            // The models' path jobs side by side on the pool: as many candidates at once as the threads hold their
            // paths' jobs (one walk's jobs are its paths).
            let together = if std::env::var("ZLC_TOTAL_ONEBYONE").is_ok() { 1 } else { (rayon::current_num_threads() / paths.set.paths.len().max(1)).max(1) };
            let order_list = order.clone();
            let k_first = y3.split(',').find_map(|x| x.strip_prefix("k=").and_then(|v| v.parse::<usize>().ok())).unwrap_or(rayon::current_num_threads().max(2));
            // LIMIT-Y3: the reference priced now if no candidate is complete and it is not yet (its W the fallback's).
            macro_rules! ensure_ref {
                () => {
                    if ref_price.is_none() && best.is_none() {
                        // research/merge: a trial the table drew already is the same draw (deterministic); reused.
                        let (p, se, sh) = match ref_trial.get() {
                            Some((p, se, sh)) => (p / scale, se / scale, sh),
                            None => {
                                let (p, se, sh, w) = draw(&mut *walks, &reference, k_draw)?;
                                work += w;
                                ref_trial.set(Some((p * scale, se * scale, sh)));
                                factor_from(p * scale);
                                (p, se, sh)
                            }
                        };
                        ref_price = Some((p * scale, se * scale, sh));
                        crate::study::yt("price reference (when needed)");
                        if !need0_looks.is_empty() {
                            w_ref = least_w(spreads.need(&need0_looks, &|l| unstepped(l.quantity, sh, kinetic_max, spreads.path(l.output))), p * scale, run_length, scouts);
                        }
                        eprintln!("TOTAL reference priced when needed: {:.4e} +- {:.2e} /us; W {:.4e}", p * scale, se * scale, w_ref);
                    }
                };
            }
            for (oi, k) in order.into_iter().enumerate() {
                let c = &nominations[k];
                let own = c.p == scouted.p;
                if c.p == top {
                    // The reference itself: walked already, complete at no model error, its W the fallback's.
                    continue;
                }
                let t_c = std::time::Instant::now();
                if !own {
                    ensure_ref!();
                }
                let w_best = best.as_ref().map_or(w_ref, |b| b.2);
                let is_booked = |p: &Retained| booked.iter().find(|(q, _)| q == p).is_some_and(|(_, np)| np.map_or(true, |x| (n as f64) < x));
                if !own && is_booked(&c.p) {
                    eprintln!("TOTAL candidate {} states: booked at its far end in an earlier round ({n} paths now): not walked", c.p.states.len());
                    record.push((c.clone(), Judgement::Incomplete, Work(0.0)));
                    continue;
                }
                let low_at = |p: f64, share: f64| least_w(spreads.need(&need0_looks, &|l| unstepped(l.quantity, share, kinetic_max, spreads.path(l.output))), p, run_length, scouts);
                // The price drawn on few states first; drawn on more only where its error (2 se, at its two ends)
                // could turn the decision it feeds.
                let price_of = |j: usize, own: bool, work: &mut Work, walks: &mut dyn Walks, made: &mut Vec<Option<(Model, f64, f64, f64)>>| -> Result<(), String> {
                    if made[j].is_some() {
                        return Ok(());
                    }
                    let cj = &nominations[j];
                    let pre = prebuilt.get(j).and_then(|m| m.lock().unwrap().take());
                    let model = if own { scout_model.clone() } else if let Some(m) = pre { m } else { { let _gm = motion_core::kt::enter(motion_core::kt::MODEL); build(&cj.p)? } };
                    crate::study::yt(&format!("price {} built", cj.p.states.len()));
                    // LIMIT-K round 6 (item 6, ZLC_K6PRICETABLE): an explicit candidate priced by the unit-price table, no
                    // probe: work a step = the scene's walked nodes a step (the reference's probes) × (a·n³ + b·n²·S) counted
                    // work a node (a, b fitted on PGC3D's and tilt0's 29 explicit models, LIMIT_K §39); its error booked as
                    // the price's standard error (the replayed verdicts' margins hold it).
                    let tabled = if !own && model.is_explicit() && std::env::var("ZLC_K6PRICETABLE").is_ok() {
                        // research/merge: the table reads the reference's trial (nodes a step, scene factor); drawn here
                        // if the lazy reference (ZLC_Y3PRICE=lazyref) has not drawn it yet.
                        if ref_trial.get().is_none() {
                            let (p_r, se_r, sh_r, w) = draw(&mut *walks, &reference, k_draw)?;
                            *work += w;
                            ref_trial.set(Some((p_r * scale, se_r * scale, sh_r)));
                            factor_from(p_r * scale);
                            crate::study::yt("price reference (for the table)");
                        }
                        Some(table_price(&model, table_factor.get()))
                    } else {
                        None
                    };
                    let (mut p, mut se, mut sh, w) = match tabled { Some(t) => t, None => draw(&mut *walks, &model, if own { k_draw } else { k_first })? };
                    crate::study::yt(&format!("price {} sampled {}", cj.p.states.len(), if tabled.is_some() { 0 } else if own { k_draw } else { k_first }));
                    (p, se) = (p * scale, se * scale);
                    *work += w;
                    if !own {
                        let walk_j = walk_estimate(&walked_by, cj.p.states.len());
                        let sure = walk_j < w_best - low_at(p + 2.0 * se, sh) || walk_j >= w_best - low_at((p - 2.0 * se).max(0.0), sh);
                        if !sure && tabled.is_some() {
                            eprintln!("K6PRICETABLE {} states: the table's price {p:.3e} does not settle the walk; probed", cj.p.states.len());
                        }
                        if !sure {
                            let (p2, se2, sh2, w) = draw(&mut *walks, &model, k_draw)?;
                            (p, se, sh) = (p2 * scale, se2 * scale, sh2);
                            *work += w;
                        }
                    }
                    made[j] = Some((model, p, se, sh));
                    Ok(())
                };
                if !own && y3_batch && !batched {
                    // LIMIT-Y3 (ZLC_Y3PRICE=batch): every candidate still to be priced, priced in one parallel draw.
                    batched = true;
                    let todo: Vec<usize> = order_list[oi..].iter().copied().filter(|&j| { let cj = &nominations[j]; cj.p != top && cj.p != scouted.p && !is_booked(&cj.p) && made[j].is_none() }).collect();
                    let mut models = Vec::with_capacity(todo.len());
                    for &j in &todo {
                        // research/merge: LIMIT-K's models built side by side before the scan (ZLC_K8BUILD) where made.
                        let pre = prebuilt.get(j).and_then(|m| m.lock().unwrap().take());
                        models.push(match pre { Some(m) => m, None => { let _gm = motion_core::kt::enter(motion_core::kt::MODEL); build(&nominations[j].p)? } });
                    }
                    crate::study::yt("price batch built");
                    // research/merge: with LIMIT-K's table (ZLC_K6PRICETABLE) the explicit ones are tabled (the reference's
                    // trial drawn first if not yet), the rest drawn together as LIMIT-Y3's batch.
                    let table_on = std::env::var("ZLC_K6PRICETABLE").is_ok();
                    let tab: Vec<bool> = models.iter().map(|m| table_on && m.is_explicit()).collect();
                    if tab.iter().any(|&t| t) && ref_trial.get().is_none() {
                        let (p_r, se_r, sh_r, w) = draw(&mut *walks, &reference, k_draw)?;
                        work += w;
                        ref_trial.set(Some((p_r * scale, se_r * scale, sh_r)));
                        factor_from(p_r * scale);
                        crate::study::yt("price reference (for the table)");
                    }
                    let refs: Vec<&Model> = models.iter().zip(&tab).filter(|(_, &t)| !t).map(|(m, _)| m).collect();
                    let mut drawn = if refs.is_empty() { Vec::new() } else { draw_many(&mut *walks, &refs, k_first)? }.into_iter();
                    let priced: Vec<Result<(f64, f64, f64, Work), String>> = models.iter().zip(&tab).map(|(m, &t)| if t { Ok(table_price(m, table_factor.get())) } else { drawn.next().expect("drawn") }).collect();
                    crate::study::yt("price batch sampled");
                    for (((j, model), r), &t) in todo.into_iter().zip(models).zip(priced).zip(&tab) {
                        let (mut p, mut se, mut sh, w) = r?;
                        (p, se) = (p * scale, se * scale);
                        work += w;
                        let walk_j = walk_estimate(&walked_by, nominations[j].p.states.len());
                        let sure = walk_j < w_best - low_at(p + 2.0 * se, sh) || walk_j >= w_best - low_at((p - 2.0 * se).max(0.0), sh);
                        if !sure && t {
                            eprintln!("K6PRICETABLE {} states: the table's price {p:.3e} does not settle the walk; probed", nominations[j].p.states.len());
                        }
                        if !sure {
                            let (p2, se2, sh2, w) = draw(&mut *walks, &model, k_draw)?;
                            (p, se, sh) = (p2 * scale, se2 * scale, sh2);
                            work += w;
                        }
                        made[j] = Some((model, p, se, sh));
                    }
                }
                price_of(k, own, &mut work, &mut *walks, &mut made)?;
                crate::study::yt(&format!("price {}", c.p.states.len()));
                let walk_c = walk_estimate(&walked_by, c.p.states.len());
                let (model, p_c, se_c, share_c) = made[k].take().expect("priced");
                prices.push((c.p.states.len(), p_c, se_c));
                if !own && std::env::var("ZLC_TOTAL_PRICEONLY").is_ok() {
                    // Research: the pricing alone, timed (the walks skipped).
                    eprintln!("TOTAL priced {} states: {:.4e} +- {:.2e} /us in {:.2} s", c.p.states.len(), p_c, se_c, t_c.elapsed().as_secs_f64());
                    continue;
                }
                if !own {
                    let low_c = low_at(p_c, share_c);
                    let worth = walk_c < w_best - low_c;
                    eprintln!("TOTAL candidate {} states: price {:.4e} +- {:.2e} /us (share {:.3}, {:.2} s); W low {:.4e}; walk est {:.4e}; best W {:.4e}: {}", c.p.states.len(), p_c, se_c, share_c, t_c.elapsed().as_secs_f64(), low_c, walk_c, w_best, if worth { "walked" } else { "not worth walking" });
                    if !worth {
                        record.push((c.clone(), Judgement::Incomplete, Work(0.0)));
                        failures.push((c.p.clone(), "not worth walking: its walk costs more than it can save".into()));
                        // Measured on tilt0: the price is not monotone in the states (16 states below 15's: fewer beats),
                        // so the least W's premise does not stand -- every later one is priced and asked.
                        continue;
                    }
                }
                if !own && together > 1 && prewalked.borrow().iter().all(|(p, _)| *p != c.p) {
                    // The next nominees in the order that are worth walking against the same best, walked with it.
                    let mut batch: Vec<usize> = Vec::new();
                    for &j in order_list[oi + 1..].iter() {
                        if batch.len() + 1 >= together {
                            break;
                        }
                        let cj = &nominations[j];
                        if cj.p == top || cj.p == scouted.p || is_booked(&cj.p) {
                            continue;
                        }
                        price_of(j, false, &mut work, &mut *walks, &mut made)?;
                        let (_, pj, _, shj) = made[j].as_ref().expect("priced");
                        if walk_estimate(&walked_by, cj.p.states.len()) < w_best - low_at(*pj, *shj) {
                            batch.push(j);
                        }
                    }
                    if !batch.is_empty() {
                        let t_b = std::time::Instant::now();
                        // LIMIT-M2 (item 6, ZLC_M2TOG): each one's kept walk from the stash, as `assess` takes it alone.
                        let from_stash = |p: &Retained| -> Option<paths::Kept> {
                            if !crate::study::m2tog() {
                                return None;
                            }
                            let mut st = stash.borrow_mut();
                            st.iter().position(|(q, at, _)| q == p && *at == paths.spacing).map(|i| st.remove(i).2)
                        };
                        let mut list: Vec<(&Model, bool, Option<paths::Kept>)> = vec![(&model, false, from_stash(&c.p))];
                        for &j in &batch {
                            list.push((&made[j].as_ref().expect("priced").0, false, from_stash(&nominations[j].p)));
                        }
                        let results = paths::walk_kept_many(&paths, &reference, list);
                        let mut pw = prewalked.borrow_mut();
                        let mut results = results.into_iter();
                        pw.push((c.p.clone(), results.next().expect("its walk")));
                        for (&j, r) in batch.iter().zip(results) {
                            pw.push((nominations[j].p.clone(), r));
                        }
                        eprintln!("TOTAL walked together: {} states with {:?} in {:.2} s", c.p.states.len(), batch.iter().map(|&j| nominations[j].p.states.len()).collect::<Vec<_>>(), t_b.elapsed().as_secs_f64());
                    }
                }
                let a = match assess(c, model, share_c, &mut work) {
                    Ok(a) => a,
                    Err(_) if longer.get().is_some() => break,
                    Err(reason) => {
                        eprintln!("NOMINEE FAILED {} states: {reason}", c.p.states.len());
                        record.push((c.clone(), Judgement::Incomplete, Work(0.0)));
                        failures.push((c.p.clone(), reason));
                        continue;
                    }
                };
                if own {
                    g_price = Some((p_c, share_c));
                    need0_looks = a.looks.clone();
                    if let Some((p_ref, se_ref, share_ref)) = ref_price {
                        w_ref = least_w(spreads.need(&need0_looks, &|l| unstepped(l.quantity, share_ref, kinetic_max, spreads.path(l.output))), p_ref, run_length, scouts);
                        eprintln!("TOTAL reference {} states: price {:.4e} +- {:.2e} /us; W {:.4e}; G price {:.4e} +- {:.2e} (the scout's {:.4e}); pricing {:.2} s", top_states, p_ref, se_ref, w_ref, p_c, se_c, scouted.work_per_us.0, t_price.elapsed().as_secs_f64());
                    } else {
                        eprintln!("TOTAL reference {} states: not priced yet (priced when a comparison reads it); G price {:.4e} +- {:.2e} (the scout's {:.4e})", top_states, p_c, se_c, scouted.work_per_us.0);
                    }
                } else {
                    judged_work += a.path_work;
                    walked_by.push((c.p.states.len(), a.path_work));
                }
                nodes_decide |= a.nodes;
                if a.nodes_any {
                    // W's lower end as the verdict would stand with its node errors gone (what halving is for).
                    let less: Vec<Look> = a.looks.iter().map(|l| Look { read: Read { x: l.read.x - l.nodes, ..l.read }, ..*l }).collect();
                    node_decided.push((c.p.states.len(), work_of(&spreads, &less, &a.errs, p_c * run_length, true) + if own { 0.0 } else { overhead(p_c, run_length, scouts) }));
                    node_k.push(if m5 { halvings_to_settle(&a.errs, &a.looks, &a.reads, most_halvings) } else { 1 });
                }
                if a.fold {
                    // W's lower end as the verdict would stand with its e_fold gone (what one more map is for).
                    let less: Vec<Look> = a.looks.iter().map(|l| Look { read: Read { x: l.read.x - l.fold, ..l.read }, ..*l }).collect();
                    fold_decided.push((c.p.states.len(), work_of(&spreads, &less, &a.errs, p_c * run_length, true) + if own { 0.0 } else { overhead(p_c, run_length, scouts) }));
                }
                let w_c = work_of(&spreads, &a.looks, &a.errs, p_c * run_length, false) + if own { 0.0 } else { overhead(p_c, run_length, scouts) };
                eprintln!("TOTAL candidate {} states judged {:?}; walk {:.4e}; W {:.4e}", c.p.states.len(), a.verdict, a.path_work, w_c);
                record.push((c.clone(), a.verdict, Work(if a.verdict == Judgement::Complete { w_c } else { 0.0 })));
                match a.verdict {
                    Judgement::Complete => {
                        if w_c < best.as_ref().map_or(f64::INFINITY, |b| b.2) {
                            best = Some((k, a, w_c));
                        }
                    }
                    Judgement::Undecided => pending.push((k, a, p_c)),
                    Judgement::Incomplete => {}
                }
            }
            if std::env::var("ZLC_TOTAL_PRICEONLY").is_ok() {
                crate::study::print_cpu("priced");
                eprintln!("EXIT after the pricing");
                std::process::exit(0);
            }
            if m5 {
                at_h += judged_work + g_work;
                // LIMIT-M6 (ZLC_M6NEST): the nodes taken again count as the lattice's at what they cost when made.
                if crate::selk::scanp::m6nest() {
                    at_h += crate::selk::scanp::nest_reused_take() * motion_core::COMPLEX;
                }
                at_would += crate::selk::kernel::ord2_would_take() * motion_core::COMPLEX;
            }
            if let Some(m) = longer.get() {
                memory = m;
                length = length_of(memory, run_length);
                kept_candidates = stash.take();
                continue;
            }
            // LIMIT-M7 (ZLC_M7MAPS): a verdict e_fold decides takes one more map (U3's way out for the fold, as halving
            // is the node error's) where its work -- the round made again at h, every node's map once more -- is less
            // than the most it saves (W of the one chosen now less that candidate's W without e_fold); else e_fold stays
            // booked. Only where a node stopped at the least number of maps (more least changes nothing otherwise).
            if m5 && crate::selk::kernel::m7maps() && !fold_decided.is_empty() {
                let w_best = best.as_ref().map_or(w_ref, |b| b.2);
                let most = fold_decided.iter().map(|x| w_best - x.1).fold(f64::NEG_INFINITY, f64::max);
                let (least, at_least) = crate::selk::kernel::m7maps_state();
                let more = most > at_h && at_least;
                motion_core::trace::line("select", || format!("M7 maps: verdicts e_fold decides {:?}; least maps {least} (a node stopped there: {at_least}); the round again {at_h:.4e} against the most it saves {most:.4e}: {}", fold_decided.iter().map(|x| x.0).collect::<Vec<_>>(), if more { "one more map" } else { "kept, booked" }));
                eprintln!("M7 maps: verdicts e_fold decides {:?}; least {least}, stopped there {at_least}; again {at_h:.4e} vs saves {most:.4e}: {}", fold_decided.iter().map(|x| x.0).collect::<Vec<_>>(), if more { "one more map" } else { "booked" });
                if more {
                    crate::selk::kernel::m7maps_more();
                    if crate::selk::scanp::m6nest() {
                        crate::selk::scanp::nest_clear();
                    }
                    kept = None;
                    kept_candidates.clear();
                    stash.borrow_mut().clear();
                    continue;
                }
            }
            // LIMIT-Y4 (ZLC_Y4=halve): a verdict a node error decides (asymptotic or not) halves h where halving's work
            // -- the round walked again at h/2, twice its walks' -- is less than the most it can save, W(the one chosen
            // now) less W's lower end of that candidate (H §20.4's comparison, the doubling's); else the node error stays
            // booked.
            let nodes_decide = if crate::study::y4("halve") {
                let w_best = best.as_ref().map_or(w_ref, |b| b.2);
                let most = node_decided.iter().map(|x| w_best - x.1).fold(f64::NEG_INFINITY, f64::max);
                // LIMIT-M5: the halvings the most-saving candidate's verdict needs, priced on all walked at h.
                let k_halve = if m5 { node_decided.iter().zip(&node_k).filter(|(x, _)| w_best - x.1 == most).map(|(_, k)| *k).next().unwrap_or(1) } else { 1 };
                // LIMIT-M6 (ZLC_M6NEST): halving k times makes only the new nodes, (2^k − 1) times the lattice's.
                let cost = if m5 && crate::selk::scanp::m6nest() { (2f64.powi(k_halve as i32) - 1.0) * at_h } else if m5 { 2f64.powi(k_halve as i32) * at_h } else { 2.0 * (judged_work + g_work) };
                let halve = !node_decided.is_empty() && most > cost;
                // LIMIT-M3 (decision 2, U3 to the scheme's order): the second order a second way out where the orders
                // are solved on a first-order cell -- the round again at h with it, its work this round's walks plus
                // the second order's would-be count on their nodes; the cheaper of the two that saves more than it costs.
                let would = if m5 { at_would } else { crate::selk::kernel::ord2_would_take() * motion_core::COMPLEX };
                if crate::study::m3order() && !node_decided.is_empty() && !crate::study::noorders() && !crate::selk::scanp::ord2() {
                    let cost2 = if m5 { at_h + would } else { judged_work + g_work + would };
                    let up = most > cost2 && (!halve || cost2 < cost);
                    motion_core::trace::line("select", || format!("order: verdicts a node error decides {:?}; halving's work {cost:.4e}, the second order's {cost2:.4e} (would-be {would:.4e}), the most they save {most:.4e}: {}", node_decided.iter().map(|x| x.0).collect::<Vec<_>>(), if up { "second order" } else if halve { "halved" } else { "kept, booked" }));
                    if up {
                        crate::study::ORD2_UP.store(true, std::sync::atomic::Ordering::Relaxed);
                        // LIMIT-M6 (ZLC_M6NEST): no first-order node is taken again with the cell's second order.
                        if crate::selk::scanp::m6nest() {
                            crate::selk::scanp::nest_clear();
                        }
                        kept = None;
                        kept_candidates.clear();
                        stash.borrow_mut().clear();
                        continue;
                    }
                }
                eprintln!("Y4 halving: verdicts a node error decides {:?}; halving's work {:.4e} against the most it saves {:.4e} (W chosen {:.4e}): {}", node_decided.iter().map(|x| x.0).collect::<Vec<_>>(), cost, most, w_best, if halve { "halved" } else { "kept, booked" });
                if m5 && halve {
                    motion_core::trace::line("select", || format!("M5 halvings at once: {k_halve} (the walked work at h {at_h:.4e}; per candidate {:?})", node_decided.iter().map(|x| x.0).zip(node_k.iter().copied()).collect::<Vec<_>>()));
                    halvings += k_halve as i32 - 1;
                }
                halve
            } else {
                nodes_decide
            };
            // LIMIT-Y5 research (ZLC_Y5HALVE2=n): the halving forced here while fewer than n.
            let nodes_decide = nodes_decide || std::env::var("ZLC_Y5HALVE2").ok().and_then(|v| v.parse::<i32>().ok()).is_some_and(|n| halvings < n);
            if nodes_decide && halvable {
                halvings += 1;
                motion_core::trace::line("select", || format!("h halved: e_nodes decides a verdict (halvings {halvings})"));
                continue;
            }
            // The pending, in the chain's order: doubled where reaching the paths its verdict needs costs less than
            // deciding it saves against the one chosen without it; else booked at the family's far end.
            ensure_ref!();
            let w_best = best.as_ref().map_or(w_ref, |b| b.2);
            let have = scouted.runs.len();
            let per_path = judged_work / n as f64;
            let mut double_to: Option<usize> = None;
            for (k, a, p_c) in pending {
                // LIMIT-Y4 (ZLC_Y4=same): the verdict's own reads, the same quantile and the same e_path.
                let (reads, targets) = if crate::study::y4("same") { (a.reads.clone(), a.looks.iter().map(|l| l.target).collect()) } else { reads_of(&a.looks, Some(&e_path_of(&a.errs, &a.looks))) };
                // The round is walked again on every path, the old ones too (the walks are not kept across a doubling).
                // LIMIT-M5: the walks are kept across a doubling (the same spacing): only the new paths are walked, at the
                // work a path has taken at h so far (every model walked on it).
                let extra = |n_pass: f64| (if m5 { at_h / n as f64 * (n_pass.ceil() - n as f64).max(0.0) } else { per_path * n_pass.max(n as f64) }) + (n_pass.ceil() as usize).saturating_sub(have) as f64 * per_us_t;
                let low = if crate::study::m4near() { work_near(&spreads, &a.looks, &reads, &a.errs, p_c * run_length) } else { work_of(&spreads, &a.looks, &a.errs, p_c * run_length, true) } + overhead(p_c, run_length, scouts);
                let saving = (w_best - low).max(0.0);
                let np = paths_for_family(n, &reads, &targets);
                let more = if std::env::var("ZLC_NODOUBLE").is_ok() { None } else { if crate::study::m4near() { doubling(n, &reads, &targets, &extra, saving).1 } else { np.and_then(|x| next_paths(n, x, &extra, saving)) } };
                eprintln!("TOTAL pending {} states at {n} paths: needs {:?} paths, extra {:.4e} against saving {:.4e} (best W {:.4e} - low {:.4e}): {}", nominations[k].p.states.len(), np.map(|x| (x * 10.0).round() / 10.0), np.map_or(f64::NAN, |x| extra(x)), saving, w_best, low, if more.is_some() { "doubled" } else { "booked at its far end" });
                if let Some(m) = more {
                    double_to = Some(m);
                    if std::env::var("ZLC_EXIT_DOUBLE").is_ok() {
                        crate::study::print_cpu("exit");
                        eprintln!("EXIT at the doubling to {m} paths");
                        std::process::exit(0);
                    }
                    break;
                }
                booked.push((nominations[k].p.clone(), np));
                let upper: Vec<Read> = reads.iter().map(|r| Read { x: far_end(r), se: 0.0, ..*r }).collect();
                if judge(&a.errs, &upper, &targets) == Judgement::Complete {
                    let w_c = work_of(&spreads, &a.looks, &a.errs, p_c * run_length, false) + overhead(p_c, run_length, scouts);
                    if w_c < best.as_ref().map_or(f64::INFINITY, |b| b.2) {
                        let mut a = a;
                        for (l, u) in a.looks.iter_mut().zip(&upper) {
                            l.read = *u;
                        }
                        best = Some((k, a, w_c));
                    }
                }
            }
            if let Some(m) = double_to {
                prev_best = best.as_ref().map(|b| nominations[b.0].p.clone());
                n = m;
                continue;
            }
            ensure_ref!();
            let spent = work.0;
            let w_chosen = best.as_ref().map_or(w_ref, |b| b.2);
            if let Some(b) = best.as_ref().filter(|_| crate::study::m4need() || std::env::var("ZLC_M4NEEDDIAG").is_ok()) {
                need_diag(&spreads, &b.1.looks, &b.1.errs, &times);
            }
            eprintln!("TOTAL chosen {} states: W {:.4e}; the selection's counted work so far {:.4e}; the reference's W {:.4e}; selection + W {:.4e} against the reference's {:.4e}: {}", best.as_ref().map_or(top_states, |b| nominations[b.0].p.states.len()), w_chosen, spent, w_ref, spent + w_chosen, w_ref, if spent + w_chosen < w_ref { "worth it" } else { "not worth it" });
            eprintln!("TOTAL prices {:?}", prices.iter().map(|(s, p, se)| format!("{s}:{p:.3e}+-{:.1}%", 100.0 * se / p)).collect::<Vec<_>>());
            crate::study::print_cpu("chosen");
            eprint!("{}", motion_core::kt::report("chosen"));
            if let Some(l) = crate::selk::scanp::k6_check_line() {
                eprintln!("{l}");
            }
            eprintln!("K7REMADE {} K7TAYLORMADE {}", crate::selk::scanp::K7_REMADE.load(std::sync::atomic::Ordering::Relaxed), crate::selk::scanp::K7_TAYLOR_MADE.load(std::sync::atomic::Ordering::Relaxed));
            if let Some(l) = crate::selk::scanp::m2t_line() {
                eprintln!("{l}");
            }
            total_chosen = best;
        }
        let mut found: Option<(usize, Assessed)> = None;
        let mut undecided: Option<(usize, Assessed)> = None;
        let mut double_to: Option<usize> = None;
        let mut nodes_decide = false;
        let mut judged_work = ref_walk.work().0;
        let mut next = if total() { nominations.len() } else { 0 };
        while next < nominations.len() {
            let k = next;
            next += 1;
            let __tp = std::time::Instant::now();
            let a = match unbounded(priced(&nominations[k], f64::INFINITY, &mut *walks, &mut work)).and_then(|(model, price, share)| {
                if std::env::var("ZLC_TIMES").is_ok() { eprintln!("TIMES candidate {} states build+price {:.2} s", nominations[k].p.states.len(), __tp.elapsed().as_secs_f64()); }
                if nominations[k].p == scouted.p {
                    g_price = Some((price, share));
                }
                assess(&nominations[k], model, share, &mut work)
            }) {
                Ok(a) => a,
                Err(_) if longer.get().is_some() => break,
                Err(reason) => {
                    eprintln!("NOMINEE FAILED {} states: {reason}", nominations[k].p.states.len());
                    record.push((nominations[k].clone(), Judgement::Incomplete, Work(0.0)));
                    failures.push((nominations[k].p.clone(), reason));
                    continue;
                }
            };
            judged_work += a.path_work;
            nodes_decide |= a.nodes;
            record.push((nominations[k].clone(), a.verdict, Work(0.0)));
            match a.verdict {
                Judgement::Complete if std::env::var("ZLC_WALKALL").is_ok() => {
                    // LIMIT-G round 7 research: a segment of a split selection walks every nominee (pooled offline).
                    if found.is_none() {
                        found = Some((k, a));
                    }
                }
                Judgement::Complete => {
                    found = Some((k, a));
                    break;
                }
                Judgement::Undecided if unified() => {
                    // LIMIT-G round 7: every undecided nominee by the one rule -- the paths the family's verdict needs
                    // (its own quantile), doubled where that costs less than deciding saves, else booked at the
                    // family's far end (the verdict's own quantile) and the scan goes on.
                    let (reads, targets) = reads_of(&a.looks, Some(&e_path_of(&a.errs, &a.looks)));
                    let have = scouted.runs.len();
                    let jw = judged_work;
                    let extra = |n_pass: f64| {
                        let more = (n_pass - n as f64).max(0.0);
                        jw / g_work * per_us_t / n as f64 * more + (n_pass.ceil() as usize).saturating_sub(have) as f64 * per_us_t
                    };
                    // The 32-state W: its trajectories at no model error (the looks' need₀) times its work per
                    // trajectory (the old code took one trajectory's work for W, so that the saving read nought).
                    let top_w = per_us_t * ref_walk.work().0 / g_work * spreads.need(&a.looks, &|_| 0.0);
                    let saving = (top_w - work_of(&spreads, &a.looks, &a.errs, a.per_trajectory, true)).max(0.0);
                    let np = paths_for_family(n, &reads, &targets);
                    let more = if std::env::var("ZLC_NODOUBLE").is_ok() { None } else { if crate::study::m4near() { doubling(n, &reads, &targets, &extra, saving).1 } else { np.and_then(|x| next_paths(n, x, &extra, saving)) } };
                    motion_core::trace::line("select", || format!("nominee {k} undecided at {n} paths: the family needs {:?} paths, extra work {:.3e} against saving {:.3e}: {}", np.map(|x| (x * 10.0).round() / 10.0), np.map_or(f64::NAN, |x| extra(x)), saving, if more.is_some() { "doubled" } else { "booked at its far end" }));
                    if let Some(m) = more {
                        if std::env::var("ZLC_EXIT_DOUBLE").is_ok() {
                            crate::study::print_cpu("exit"); eprintln!("EXIT at the doubling to {m} paths (nominee {k})");
                            std::process::exit(0);
                        }
                        double_to = Some(m);
                        break;
                    }
                    let upper: Vec<Read> = reads.iter().map(|r| Read { x: far_end(r), se: 0.0, ..*r }).collect();
                    if judge(&a.errs, &upper, &targets) == Judgement::Complete {
                        let mut a = a;
                        for (l, u) in a.looks.iter_mut().zip(&upper) {
                            l.read = *u;
                        }
                        found = Some((k, a));
                        break;
                    }
                }
                Judgement::Undecided => {
                    undecided = Some((k, a));
                    break;
                }
                Judgement::Incomplete => {}
            }
        }
        // A candidate's τ_mem grew L (spec §6): the round again on the longer paths.
        if let Some(m) = longer.get() {
            memory = m;
            length = length_of(memory, run_length);
            kept_candidates = stash.take();
            continue;
        }
        // h halved where e_nodes decides a verdict and its 4h check is not asymptotic (spec 16 §11), its least set by
        // the accounts alone (above).
        if nodes_decide && halvable {
            halvings += 1;
            motion_core::trace::line("select", || format!("h halved: e_nodes decides a verdict (halvings {halvings})"));
            continue;
        }
        if let Some(m) = double_to {
            n = m;
            continue;
        }
        // LIMIT-G round 5 (ZLC_EARLYHALVE): a later nomination whose verdict e_nodes decides halves h at once too.
        let mut late_nodes = false;
        // The doubling (spec §5).
        if let Some((k, a)) = undecided.take() {
            let worst = a
                .looks
                .iter()
                .max_by(|x, y| (x.read.most(CONFIDENCE) / x.target).total_cmp(&(y.read.most(CONFIDENCE) / y.target)))
                .copied();
            if let Some(l) = worst {
                let q = motion_stats::student_t_quantile(l.read.nu, 0.5 * tail());
                let have = scouted.runs.len();
                let extra = |n_pass: f64| {
                    let more = (n_pass - n as f64).max(0.0);
                    judged_work / g_work * per_us_t / n as f64 * more + (n_pass.ceil() as usize).saturating_sub(have) as f64 * per_us_t
                };
                // The saving against the 32-state W (none complete found yet).
                let top_w = per_us_t * ref_walk.work().0 / g_work;
                let saving = (top_w - work_of(&spreads, &a.looks, &a.errs, a.per_trajectory, true)).max(0.0);
                if let Some(more) = paths_needed(n, l.read.x, 0.0, l.read.se, q, l.target, &extra, saving) {
                    n = more;
                    continue;
                }
            }
            // Still undecided at the stop: booked at its direct part's upper end, the reason "不划算" (spec §5); judged
            // there, it is complete, or the scan goes on past it to the first complete.
            let (reads, targets) = reads_of(&a.looks, Some(&e_path_of(&a.errs, &a.looks)));
            let upper: Vec<Read> = reads.iter().map(|r| Read { x: r.most(CONFIDENCE), se: 0.0, ..*r }).collect();
            if judge(&a.errs, &upper, &targets) == Judgement::Complete {
                let mut a = a;
                for (l, u) in a.looks.iter_mut().zip(&upper) {
                    l.read = *u;
                }
                found = Some((k, a));
            } else {
                while next < nominations.len() {
                    let j = next;
                    next += 1;
                    let b = match unbounded(priced(&nominations[j], f64::INFINITY, &mut *walks, &mut work)).and_then(|(model, _, share)| assess(&nominations[j], model, share, &mut work)) {
                        Ok(b) => b,
                        Err(_) if longer.get().is_some() => break,
                        Err(reason) => {
                            record.push((nominations[j].clone(), Judgement::Incomplete, Work(0.0)));
                            failures.push((nominations[j].p.clone(), reason));
                            continue;
                        }
                    };
                    record.push((nominations[j].clone(), b.verdict, Work(0.0)));
                    if b.nodes && halvable && std::env::var("ZLC_EARLYHALVE").is_ok() {
                        late_nodes = true;
                        break;
                    }
                    if b.verdict == Judgement::Complete {
                        found = Some((j, b));
                        break;
                    }
                }
            }
        }
        if let Some(m) = longer.get() {
            memory = m;
            length = length_of(memory, run_length);
            kept_candidates = stash.take();
            continue;
        }
        if late_nodes {
            found = None;
            halvings += 1;
            motion_core::trace::line("select", || format!("h halved: e_nodes decides a later nomination's verdict (halvings {halvings})"));
            continue;
        }
        // The first complete one's W on its own step; each later nomination whose W's lower end (no model error, at the
        // first level's cost) lies below the least W found is judged and short-scouted in turn (spec §4 steps 3–4).
        let mut chosen: Option<(usize, Assessed, f64)> = total_chosen;
        if let Some((k, a)) = found {
            let per_us = if nominations[k].p == scouted.p {
                Ok(scouted.work_per_us.0)
            } else {
                if std::env::var("ZLC_PRICE_G").is_ok() {
                    // LIMIT-G round 7: the found one's price a µs by its path work against G's (as `per_trajectory`),
                    // not its own tables built and stepped.
                    Ok(scouted.work_per_us.0 * a.path_work / g_work)
                } else {
                walks.scout_cost(&a.model).map(|(w_us, w)| {
                    work += w;
                    w_us
                })
                }
            };
            let own = nominations[k].p == scouted.p;
            match per_us {
                Ok(per_us) => {
                    let w = work_of(&spreads, &a.looks, &a.errs, per_us * run_length, false)
                        + if own { 0.0 } else { overhead(per_us, run_length, scouted.runs.len()) };
                    if let Some(r) = record.iter_mut().find(|r| r.0 == nominations[k]) {
                        r.2 = Work(w);
                    }
                    chosen = Some((k, a, w));
                }
                Err(reason) => {
                    if let Some(r) = record.iter_mut().find(|r| r.0 == nominations[k]) {
                        r.1 = Judgement::Incomplete;
                    }
                    failures.push((nominations[k].p.clone(), reason));
                }
            }
            // need₀(u): the trajectories the looks need at no model error but the share u no step leaves, booked whole
            // (`unstepped`); the targets and the scout's spreads alone besides.
            let looks0 = chosen.as_ref().map_or(Vec::new(), |c| c.1.looks.clone());
            let need0 = |share: f64| spreads.need(&looks0, &|l| unstepped(l.quantity, share, kinetic_max, spreads.path(l.output)));
            // No nominee can cost less where the scouted model's own least W is no less than the least found (the
            // premise at `least_w`); each later one is judged while its own least W stands below the least found.
            let scouts = scouted.runs.len();
            // The cap: the price a µs at which the least W stands at the least found, at the share nought -- need₀
            // grows with the share, so no price at or past it leaves a least W below (`least_w` is linear in it).
            let cap_of = |best: f64| best / least_w(need0(0.0), 1.0, run_length, scouts);
            let found_w = chosen.as_ref().map_or(f64::INFINITY, |x| x.2);
            let floor = match g_price {
                Some((price, share)) => Ok(least_w(need0(share), price, run_length, scouts)),
                None => walks.first_rung_cost(&scout_model, cap_of(found_w)).map(|p| match p {
                    Price::Below { per_us, share, work: w } => {
                        work += w;
                        least_w(need0(share), per_us, run_length, scouts)
                    }
                    Price::Above { work: w } => {
                        work += w;
                        f64::INFINITY
                    }
                }),
            };
            let above: &[Candidate] = match floor {
                Ok(f) if f < chosen.as_ref().map_or(f64::INFINITY, |x| x.2) => &nominations[k + 1..],
                Ok(_) => &[],
                Err(reason) => {
                    failures.push((scouted.p.clone(), reason));
                    &[]
                }
            };
            for (j, c) in above.iter().enumerate().map(|(j, c)| (j + k + 1, c)) {
                let best = chosen.as_ref().map_or(f64::INFINITY, |x| x.2);
                let (model, share, low) = match priced(c, cap_of(best), &mut *walks, &mut work) {
                    Ok((model, Some((price, share)))) => (model, share, least_w(need0(share), price, run_length, scouts)),
                    Ok((model, None)) => (model, 0.0, f64::INFINITY),
                    Err(reason) => {
                        record.push((c.clone(), Judgement::Incomplete, Work(0.0)));
                        failures.push((c.p.clone(), reason));
                        continue;
                    }
                };
                // The nominations are in the chain's order, each one's states more than the last's: by the premise its
                // least W is no less than this one's, so none above can cost less (the prototype's `break`).
                if !(low < best) {
                    break;
                }
                let mut b = match assess(c, model, share, &mut work) {
                    Ok(b) => b,
                    Err(_) if longer.get().is_some() => break,
                    Err(reason) => {
                        record.push((c.clone(), Judgement::Incomplete, Work(0.0)));
                        failures.push((c.p.clone(), reason));
                        continue;
                    }
                };
                let mut wb = 0.0;
                if b.verdict == Judgement::Complete {
                    let priced_b = if std::env::var("ZLC_PRICE_G").is_ok() { Ok((scouted.work_per_us.0 * b.path_work / g_work, Work::default())) } else { walks.scout_cost(&b.model) };
                    match priced_b {
                        Ok((w_us, w)) => {
                            work += w;
                            wb = work_of(&spreads, &b.looks, &b.errs, w_us * run_length, false) + overhead(w_us, run_length, scouts);
                        }
                        Err(reason) => {
                            b.verdict = Judgement::Incomplete;
                            failures.push((c.p.clone(), reason));
                        }
                    }
                }
                record.push((c.clone(), b.verdict, Work(wb)));
                if b.verdict == Judgement::Complete && wb < best {
                    chosen = Some((j, b, wb));
                }
            }
        }
        // P = the complete candidate of least W; none complete, the chain's top (spec §4).
        if let Some(m) = longer.get() {
            memory = m;
            length = length_of(memory, run_length);
            kept_candidates = stash.take();
            continue;
        }
        let (p, errs, looks, model) = match chosen {
            Some((k, a, _)) => (nominations[k].p.clone(), a.errs, a.looks, a.model),
            None => {
                let zero = times.iter().map(|&t| ModelErrors { t, entries: Vec::new() }).collect();
                (top.clone(), zero, Vec::new(), reference.clone())
            }
        };
        let e_path = e_path_of(&errs, &looks);
        if motion_core::trace::on() {
            let (without, targets) = reads_of(&looks, None);
            let (with, _) = reads_of(&looks, Some(&e_path));
            let (bare, booked) = (judge(&errs, &without, &targets), judge(&errs, &with, &targets));
            let judged: Vec<String> = record.iter().map(|(c, j, _)| format!("{}:{j:?}", c.p.states.len())).collect();
            counts.push(("h_us".into(), format!("{:.6}", paths.spacing)));
            counts.push(("substeps".into(), paths.substeps.to_string()));
            counts.push(("length_us".into(), format!("{length:.3}")));
            counts.push(("paths".into(), paths.set.paths.len().to_string()));
            counts.push(("judged".into(), judged.join(",")));
            counts.push(("chosen".into(), p.states.len().to_string()));
            for (i, (t, _)) in tightest(&looks, &with, &targets).into_iter().enumerate() {
                counts.push((format!("tight{}", i + 1), t));
            }
            motion_core::trace::line("select", || format!("chosen {} states; the recheck's condition: without e_path {bare:?}, with {booked:?}", p.states.len()));
            if crate::selk::scanp::m6nest() {
                crate::selk::scanp::nest_clear();
                let o = std::sync::atomic::Ordering::Relaxed;
                if crate::selk::scanp::m7compact() {
                    eprintln!("{}", crate::selk::scanp::m7parts_line());
                }
                motion_core::trace::line("select", || format!("M6 nest: nodes taken again {}, kept {}, most bytes kept {:.1} MB", crate::selk::scanp::NEST_TAKEN.load(o), crate::selk::scanp::NEST_PUT.load(o), crate::selk::scanp::NEST_PEAK.load(o) as f64 / 1048576.0));
            }
            motion_core::trace::line("select", || format!("counts {}", counts.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" ")));
        }
        if std::env::var("ZLC_EXIT_CHOSEN").is_ok() {
            crate::study::print_cpu("exit"); eprintln!("EXIT after the choice: {} states", p.states.len());
            std::process::exit(0);
        }
        let context = Context { reference, chosen: model, atom, times, n, spacing: paths.spacing, substeps: paths.substeps, length, run: run_length, memory, anchor, step: scouted.tau, floors: *floors, looks, e_path };
        return Ok((Choice { p, accounts: errs, record, failures, context: Some(Arc::new(context)) }, work));
    }
}

/// The stage log's account of one walk of the paths (`motion_core::trace`): its nodes on the start segments and the
/// run's ends, the reference's and G's counted work, its wall time; its nodes and work kept for the selection's counts.
fn trace_walk(what: &str, paths: &crate::paths::Paths, work: (Work, Work), begun: std::time::Instant, counts: &mut Vec<(String, String)>) {
    if !motion_core::trace::on() {
        return;
    }
    let start: usize = paths.set.paths.iter().filter(|p| !p.late).map(|p| p.nodes.len()).sum();
    let late: usize = paths.set.paths.iter().filter(|p| p.late).map(|p| p.nodes.len()).sum();
    counts.push((format!("nodes.{what}"), format!("{start}+{late}")));
    counts.push((format!("work.{what}"), format!("{:.4e}+{:.4e}", work.0 .0, work.1 .0)));
    crate::study::end(what);
    crate::study::dump(what, start + late);
    if std::env::var("ZLC_STOPAT").ok().as_deref() == Some(what) {
        eprintln!("STOPAT {what}: {:.2} s", begun.elapsed().as_secs_f64());
        std::process::exit(0);
    }
    motion_core::trace::line("select", || {
        format!(
            "walk {what}: {} paths, nodes {start} start + {late} run's end, h {:.4} µs, {} sub-steps, L {:.1} µs; work reference {:.3e}, G {:.3e}; {:.1} s",
            paths.set.paths.len(),
            paths.spacing,
            paths.substeps,
            paths.length,
            work.0 .0,
            work.1 .0,
            begun.elapsed().as_secs_f64()
        )
    });
}

/// The three looks nearest their targets by their upper ends (`Read::most` at CONFIDENCE over the target), as the stage
/// log shows them: `quantity@output:ratio`, then the read, its SE and the target.
fn tightest(looks: &[Look], reads: &[Read], targets: &[f64]) -> Vec<(String, String)> {
    let mut rows: Vec<(f64, usize)> = reads.iter().zip(targets).enumerate().map(|(i, (r, t))| (r.most(CONFIDENCE) / t, i)).collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    rows.iter()
        .take(3)
        .map(|&(ratio, i)| (format!("{:?}@{}:{ratio:.3}", looks[i].quantity, looks[i].output), format!("read {:.3e}, se {:.3e}, target {:.3e}", reads[i].x, reads[i].se, targets[i])))
        .collect()
}

/// The levels below the walks' step the probe goes to at most (the prototype's `FINEST_LEVEL`, impl-s select.rs l.570:
/// a bound on the work, not on the accuracy; a level still short of its shares there is taken as it is).
const FINEST_LEVEL: i32 = 6;

/// The reference's and G's walks of `walk_kept_many`, in that order.
fn two<T>(mut v: Vec<T>) -> (T, T) {
    let g = v.pop().expect("G's");
    let r = v.pop().expect("the reference's");
    (r, g)
}

/// L of a τ_mem (spec §6, §9.1): MEMORIES·τ_mem, at most the run T, the prototype's L = min(T, 5τ_mem) (the paths' nodes
/// stand on the walks' own lattice); T where τ_mem is not finite. Not a whole number of windows: the last window is cut
/// at L (`strata::grid`).
fn length_of(memory: f64, run: f64) -> f64 {
    if !memory.is_finite() {
        return run;
    }
    static M: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    let k = *M.get_or_init(|| std::env::var("ZLC_LMEM").ok().and_then(|v| v.parse().ok()).unwrap_or(5.0));
    run.min(k * memory)
}

/// The longest τ_mem over the runs' start states (`paths::initial_memory` at t = 0 on each trajectory's start; the
/// prototype's `paths::memory` at each trail's first checkpoint, impl-s solve.rs l.2916–2918), infinite where none
/// separates. Independent of the outputs read. Work: the start nodes', counted.
pub(crate) fn starts_memory(reference: &Model, runs: &[(Trajectory, Outcome)]) -> (f64, Work) {
    let mut work = Work::default();
    let mut memory = f64::INFINITY;
    for (t, _) in runs {
        let (m, w) = paths::initial_memory(reference, 0.0, t.start.r, t.start.kappa);
        work += w;
        if m.is_finite() {
            memory = if memory.is_finite() { memory.max(m) } else { m };
        }
    }
    (memory, work)
}

/// A candidate's walk stopped by its τ_mem: L grows (spec §6), the round goes again.
const LONGER: &str = "τ_mem 加长了路径";

/// The paths' node spacing and sub-steps (spec 16 §11; the prototype's `spacing`, impl-s select.rs l.591, l.754–774):
/// on the probe -- the longest start segment's walk on [0, min(its reach, max(τ_mem, τ))], from its replay at 0 --,
/// the slow set fixed once on the reference at the coarsest level (`paths::probe_cut`, the prototype's l.760), the
/// reference and the pilot's model advanced at h from the walks' step τ doubled while eight nodes are left, the
/// each level walked first at one sub-step, h halved at once where its e_nodes is past its shares (sub-steps lower
/// e_steps alone), else the sub-steps doubled while the pilot's A's e_steps is past its shares (h kept); h halved
/// until its e_nodes with e_steps is within them (the shown rows' `share`, the rate's and the force's
/// `motion_share`, relative) and no larger than half the coarser level's; down to τ·2^−FINEST_LEVEL at most. No P2
/// on the probe: it sets the node spacing alone, the slow set's sufficiency is P2's on the walks proper (the
/// coordinator's ruling of 2026-11-26, withdrawing round 15's "the first window past τ_mem": the rows read every
/// window, as the prototype's). Every path and candidate take it. Work: the probe's walks, counted.
fn probe_spacing(scouted: &Scouted, reference: &Model, pilot: &Model, walks: &dyn Walks, paths: &crate::paths::Paths, build: &(dyn Fn(&Retained) -> Result<Model, String> + Sync), atom: &Atom) -> Result<(f64, usize, Work), String> {
    let mut work = Work::default();
    let step = scouted.tau;
    let reach = |p: &crate::paths::Path| p.nodes.last().map_or(0.0, |n| n.0);
    let longest = paths.set.paths.iter().filter(|p| !p.late).fold(None::<&crate::paths::Path>, |best, p| match best {
        Some(b) if reach(b) >= reach(p) => Some(b),
        _ => Some(p),
    });
    let longest = longest.ok_or("no path to probe on")?;
    let span = reach(longest).min(paths.memory.max(step));
    if !(span > 0.0) {
        return Err("the probe's walk does not leave its start".into());
    }
    let one = strata::stretch(&scouted.runs, pilot, walks, longest.walk, 0.0, span)?.ok_or("the probe's walk holds no reading")?;
    let window = (0.0, span);
    motion_core::trace::line("select", || format!("probe on walk {} over [0, {span:.2}] µs", longest.walk));
    // LIMIT-M4 (ZLC_M4PROBEWIN): the verdict's own windows on [0, span] (the start segment's grid, cut at span).
    let (pw, pids): (Vec<(f64, f64)>, Vec<u64>) = if crate::study::m4probewin() {
        paths.windows.iter().zip(&paths.window_ids).filter(|(w, id)| *id >> 32 == 0 && w.0 < span).map(|(w, id)| ((w.0, w.1.min(span)), *id)).unzip()
    } else {
        (vec![window], vec![0])
    };
    let (pw, pids) = if pw.is_empty() { (vec![window], vec![0]) } else { (pw, pids) };
    if crate::study::m4probewin() {
        motion_core::trace::line("select", || format!("probe windows {}", pw.iter().map(|w| format!("[{:.2}, {:.2}]", w.0, w.1)).collect::<Vec<_>>().join(" ")));
    }
    // LIMIT-M5 (ZLC_M5FLOW): the probe on every start path (the longest first: its slow set is the probe's), each from
    // its replay at 0 to its reach or the span -- the verdict's reading is their mean (U1), not one path's.
    let mut set = vec![one];
    if crate::study::m5flow() {
        for p in paths.set.paths.iter().filter(|p| !p.late && p.walk != longest.walk) {
            let to = reach(p).min(span);
            if to > 0.0 {
                if let Some(q) = strata::stretch(&scouted.runs, pilot, walks, p.walk, 0.0, to)? {
                    set.push(q);
                }
            }
        }
        motion_core::trace::line("select", || format!("probe on {} start paths (their mean, the verdict's reading)", set.len()));
    }
    let probe = crate::paths::Paths { set: crate::paths::PathSet { paths: set }, spacing: paths.spacing, length: span, windows: pw, window_ids: pids, run: paths.run, late: None, substeps: 1, step: paths.step, memory: 0.0 };
    let mut h = step;
    while 2.0 * h * 8.0 <= span {
        h *= 2.0;
    }
    let finest = step * 0.5f64.powi(FINEST_LEVEL);
    let most_substeps = 1usize << FINEST_LEVEL;
    // LIMIT-G round 4 (ZLC_MARGIN): no shares -- the probe asks only that the node error alone stays below the targets
    // themselves and converges; what it leaves is booked into the looks (e_nodes, and the temperature's by ZLC_TNODES)
    // and h halved where it decides a verdict.
    let (rows, motion) = if std::env::var("ZLC_MARGIN").is_ok() { (motion_core::units::POPULATION_TARGET, motion_core::units::TEMPERATURE_TARGET) } else { (paths::share(), paths::motion_share()) };
    // LIMIT-Y4 (ZLC_Y4=probe): the probe reads what the verdict reads and it can read on one path -- the rows; the
    // rate-and-force proxy dropped.
    let motion = if crate::study::y4("probe") { f64::INFINITY } else { motion };
    let mut sub = 1usize;
    let mut cut = None;
    // Per level h and the pilot's A's e_nodes (the convergence's reference).
    let mut levels: Vec<(f64, paths::ProbeErrors)> = Vec::new();
    loop {
        let at = strata::at_spacing(&probe, &scouted.runs, walks, h, sub)?;
        let k = match cut {
            Some(k) => k,
            None => {
                let first = at.set.paths.first().ok_or("a probe without its path")?;
                let (k, w) = paths::probe_cut(first, reference)?;
                work += w;
                cut = Some(k);
                k
            }
        };
        let begun = std::time::Instant::now();
        crate::study::begin();
        // LIMIT-M4 (item 2, ZLC_M4PORDER): the second order's would-be count on this level's first-order nodes.
        let porder = crate::study::m4porder() && crate::study::m3order() && !crate::study::noorders() && !crate::selk::scanp::ord2();
        if porder {
            let _ = crate::selk::kernel::ord2_would_take();
        }
        let (e, w) = paths::probe(&at, reference, pilot, k)?;
        // The would-be count of the reference's and G's first-order nodes at this level alone (before the probe top's
        // walks add theirs).
        let would = if porder { crate::selk::kernel::ord2_would_take() * motion_core::COMPLEX } else { 0.0 };
        work += w;
        levels.push((h, e));
        crate::study::yt(&format!("probe level h {h:.4}"));
        // LIMIT-G round 6 (ZLC_PROBE_TOP): the margin the verdict will leave, read on the probe's walk -- the
        // nominations of the probe's own accounts walked on it in their order, the first whose model difference
        // with its node error lies within the targets (the predicted complete); where its node error booked
        // turns it past them, the node error decides and h is halved here (the registered rule: a node error booked
        // may not decide the verdict; EARLYHALVE stays the check on the full walks).
        let top_halves = |at: &crate::paths::Paths, e: paths::ProbeErrors, work: &mut Work| -> Result<bool, String> {
            let mut halve = false;
            crate::study::yt("probe top begin");
            match crate::paths::run(&at, &[reference, pilot]) {
                Ok((acc, w)) => {
                    *work += w;
                    let noms: Vec<Candidate> = nominate(&acc, atom).into_iter().filter(|c| scouted.p.states.iter().all(|x| c.p.states.contains(x))).collect();
                    for c in &noms {
                        // G itself first (its probe at h is this level's own, `e`).
                        let ec = if c.p == scouted.p {
                            e
                        } else {
                            let model = { let _gm = motion_core::kt::enter(motion_core::kt::MODEL); build(&c.p)? };
                            let (ec, w) = paths::probe(&at, reference, &model, k)?;
                            *work += w;
                            ec
                        };
                        let (er, et) = (ec.nodes[0] + ec.steps[0], ec.nodes[1] + ec.steps[1]);
                        let rows_only = std::env::var("ZLC_Y3PROBE").as_deref() == Ok("rows") || crate::study::y4("probe");
                        let complete = ec.diff[0] <= motion_core::units::POPULATION_TARGET && (rows_only || ec.diff[1] <= motion_core::units::TEMPERATURE_TARGET);
                        motion_core::trace::line("select", || format!("probe top: h {h:.4} nominee {} states: difference {:.3e} / {:.3e}, node error {er:.3e} / {et:.3e}{}", c.p.states.len(), ec.diff[0], ec.diff[1], if complete { " -- the predicted complete" } else { "" }));
                        if complete {
                            // Complete without its node error; with it booked, not: the node error decides.
                            halve = ec.diff[0] + er > motion_core::units::POPULATION_TARGET || (!rows_only && ec.diff[1] + et > motion_core::units::TEMPERATURE_TARGET);
                            break;
                        }
                    }
                }
                Err(e) => motion_core::trace::line("select", || format!("probe top: no accounts ({e})")),
            }
            crate::study::yt("probe top end");
            Ok(halve)
        };
        let coarser = levels.iter().rev().skip(1).find(|l| l.0 > h).map(|l| l.1);
        YTAKE_HERE.store(std::env::var("ZLC_YTAKE").ok().and_then(|v| v.parse::<f64>().ok()).is_some_and(|x| h <= x * (1.0 + 1e-9)), std::sync::atomic::Ordering::Relaxed);
        let decide = |e: paths::ProbeErrors, work: &mut Work| -> Result<ProbeNext, String> {
            let next = probe_next(e, sub, h <= finest, sub >= most_substeps, coarser, (rows, motion));
            Ok(if matches!(next, ProbeNext::Take(_)) && std::env::var("ZLC_PROBE_TOP").is_ok() && h > finest && top_halves(&at, e, work)? {
                ProbeNext::Halve("h halved: the node error would decide the predicted complete nominee's verdict")
            } else {
                next
            })
        };
        let mut next = decide(e, &mut work)?;
        let mut e = e;
        // LIMIT-M4 (item 2, ZLC_M4PORDER): the probe reads the cell's order as the verdict does (U1) -- where this
        // level would halve h on a first-order cell with the orders solved and one sub-step, the same h with the second
        // order is the other way out; its work this level's walks plus the second order's would-be count on their
        // nodes, against halving's, twice this level's (U3: the cheaper; the probe's own re-read is the price of
        // looking). Taken where the second order passes here; else back to the first order and halved.
        if let ProbeNext::Halve(why) = next {
            if porder && h > finest && sub == 1 {
                let (halving, up) = (2.0 * w.0, w.0 + would);
                if up < halving {
                    crate::study::ORD2_UP.store(true, std::sync::atomic::Ordering::Relaxed);
                    let (e2, w2) = paths::probe(&at, reference, pilot, k)?;
                    work += w2;
                    let n2 = decide(e2, &mut work)?;
                    let took = matches!(n2, ProbeNext::Take(_));
                    motion_core::trace::line("select", || format!("probe order at h {h:.4}: first order {why} (e_nodes {:.3e}); halving's work {halving:.4e}, the second order's {up:.4e} (would-be {would:.4e}); second order e_nodes {:.3e} / {:.3e}: {}", e.nodes[0], e2.nodes[0], e2.nodes[1], if took { "taken" } else { "not taken, halved" }));
                    if took {
                        levels.pop();
                        levels.push((h, e2));
                        e = e2;
                        next = ProbeNext::Take("taken with the second order (cheaper than halving)");
                    } else {
                        crate::study::ORD2_UP.store(false, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            }
        }
        let level = |then: &str| {
            let nodes = at.set.paths.first().map_or(0, |p| p.nodes.len());
            motion_core::trace::line("select", || {
                format!(
                    "probe h {h:.4} µs, {sub} sub-steps, {nodes} nodes, P {k}: e_nodes {:.3e} / {:.3e}, e_steps {:.3e} / {:.3e} against {rows:.1e} / {motion:.1e}; {:.2} s; {then}",
                    e.nodes[0], e.nodes[1], e.steps[0], e.steps[1], begun.elapsed().as_secs_f64()
                )
            })
        };
        match next {
            ProbeNext::Halve(why) => level(why),
            ProbeNext::Double => {
                level("sub-steps doubled");
                sub *= 2;
                continue;
            }
            ProbeNext::Take(why) => {
                level(why);
                if let Some((_, e)) = levels.last() {
                    *crate::study::PROBE_MOTION.lock().unwrap() = e.nodes[1] + e.steps[1];
                }
                if std::env::var("ZLC_PROBE_XAD").is_ok() {
                    crate::study::yt("probe before X1");
                    let (x, w) = paths::probe_orders(&at, reference, pilot, k)?;
                    crate::study::yt("probe X1");
                    work += w;
                    *crate::study::PROBE_XAD.lock().unwrap() = x[1];
                    *crate::study::PROBE_XAD_ROWS.lock().unwrap() = x[0];
                    motion_core::trace::line("select", || format!("probe X1 two-level estimate (orders against none) at h {h:.4} µs: rows {:.3e}, rate and force {:.3e} (relative)", x[0], x[1]));
                }
                // LIMIT-K round 4 (ZLC_KFINE=n): the probe's path again at h/2 … h/2ⁿ, dumped (ZLC_KPATHS); ZLC_KFINE_EXIT ends here.
                if let Some(n) = std::env::var("ZLC_KFINE").ok().and_then(|v| v.parse::<i32>().ok()) {
                    for j in 1..=n {
                        let fine = strata::at_spacing(&probe, &scouted.runs, walks, h * 0.5f64.powi(j), sub)?;
                        crate::selk::dump_paths(&fine, &format!("fine{j}"));
                    }
                    if std::env::var("ZLC_KFINE_EXIT").is_ok() {
                        eprintln!("KFINE dumped; exit");
                        std::process::exit(0);
                    }
                }
                return Ok((h, sub, work));
            }
        }
        // The next level from one sub-step again (the coordinator's ruling of 2026-11-26): a coarser level's
        // sub-steps are not carried down.
        (h, sub) = (0.5 * h, 1);
    }
}

/// LIMIT-K round 8: the models built side by side (ZLC_K8BUILD), read once.
/// LIMIT-K round 6 (ZLC_K6PRICETABLE): an explicit model's price by the unit-price table -- the scene's walked nodes a
/// step (the reference's trial) × (2143·n³ + 4596·n²·S) counted work a node, times the scene factor (ZLC_K8PFAC, else
/// 1); its standard error booked as 30 % (LIMIT_K §38). research/merge: one function for the scan and the batch.
fn table_price(model: &Model, factor: f64) -> (f64, f64, f64, Work) {
    let ns = f64::from_bits(motion_step::PRICED_NODES.load(std::sync::atomic::Ordering::Relaxed));
    let tau = f64::from_bits(motion_step::PRICED_TAU.load(std::sync::atomic::Ordering::Relaxed));
    let n = model.layout().n as f64;
    let s_ = model.layout().beats.len() as f64;
    let p = ns * (2143.0 * n * n * n + 4596.0 * n * n * s_) / tau * factor;
    (p, 0.3 * p, 0.0, Work::default())
}

pub(crate) fn k8_build() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("ZLC_K8BUILD").is_ok())
}

/// What a probe level decides (`probe_next`).
#[derive(Clone, Copy, Debug, PartialEq)]
enum ProbeNext {
    /// h halved, the next level from one sub-step; and why.
    Halve(&'static str),
    /// The sub-steps doubled at this h.
    Double,
    /// This level taken; and why.
    Take(&'static str),
}

/// A probe level's decision from its accounts `e` at `sub` sub-steps (the coordinator's ruling of 2026-11-26): at one
/// sub-step, e_nodes past its shares halves h at once -- more sub-steps lower e_steps alone (PGC3D: at h 7.59 and
/// 3.79 µs e_nodes 3.1e-2 / 5.0e-1 and 4.0e-2 / 5.6e-1 at one sub-step, 1.3e-2 / 2.9e-1 and 3.7e-2 / 2.7e-1 at
/// sixteen, the shares 2e-3 / 4e-3); else e_steps past its shares doubles the sub-steps (to `most` at most); else the
/// level is taken where e_nodes with e_steps is within the shares and no larger than half the coarser level's
/// (`coarser`), or at the finest level; else h halved.
/// LIMIT-Y (ZLC_YTAKE): set by `probe_spacing` at a level at or finer than ZLC_YTAKE.
static YTAKE_HERE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn probe_next(e: paths::ProbeErrors, sub: usize, finest: bool, most: bool, coarser: Option<paths::ProbeErrors>, shares: (f64, f64)) -> ProbeNext {
    let (rows, motion) = shares;
    if sub == 1 && (e.nodes[0] > rows || e.nodes[1] > motion) && !finest {
        return ProbeNext::Halve("h halved: e_nodes past its shares");
    }
    if (e.steps[0] > rows || e.steps[1] > motion) && !most {
        return ProbeNext::Double;
    }
    let met = e.nodes[0] + e.steps[0] <= rows && e.nodes[1] + e.steps[1] <= motion;
    let converging = coarser.is_some_and(|c| e.nodes[0] <= 0.5 * c.nodes[0] && e.nodes[1] <= 0.5 * c.nodes[1]) || YTAKE_HERE.load(std::sync::atomic::Ordering::Relaxed);
    if met && converging {
        ProbeNext::Take("taken")
    } else if finest {
        ProbeNext::Take("taken at the finest level")
    } else if met {
        ProbeNext::Halve("h halved: not yet converging")
    } else {
        ProbeNext::Halve("h halved")
    }
}

/// One nomination walked and judged.
struct Assessed {
    model: Model,
    errs: Vec<ModelErrors>,
    looks: Vec<Look>,
    verdict: Judgement,
    /// Whether e_nodes decides its verdict.
    nodes: bool,
    /// LIMIT-Y4 research: the reads the verdict was taken on (ZLC_Y4=same), and whether its verdict without any
    /// look's node error (asymptotic or not) differs (ZLC_Y4=halve).
    reads: Vec<Read>,
    nodes_any: bool,
    /// LIMIT-M7 (ZLC_M7MAPS): whether its verdict without any look's e_fold differs.
    fold: bool,
    /// Its walk's counted work on the paths, and its work per trajectory before a short scout (G's per µs × T,
    /// scaled by the paths' work).
    path_work: f64,
    per_trajectory: f64,
}

/// A candidate's W lower end (the prototype's "least W", solve.rs l.484–489, l.3152–3160, l.3250–3260): at no model
/// error -- need₀ the trajectories the looks need at A = 0 (`need::Spreads::need`) --, at its price a µs at the ladder's
/// first rung, over the run, with the
/// scout's and the pilot's again on it (`overhead`). Its premise, the prototype's own words: "A model with more states
/// works no less a µs at the same step than the pilot's (its states more): at the ladder's first rung -- the longest
/// its own scout may stand at --, at no model error, its pilot again, its W is no less than that bound."
fn least_w(need0: f64, price: f64, length: f64, scouts: usize) -> f64 {
    need0 * price * length + overhead(price, length, scouts)
}

/// The scout's and the pilot's again on a model not the scouted one, at its price a µs (the prototype's `again` and
/// `scout_of`, solve.rs l.2993, l.3260: 1.5 × the pilot's trajectories -- the scout's groups × GROUP -- and 1.5 × the
/// scout's, over the run; two levels, the companion's at most half the run level's work).
fn overhead(price: f64, length: f64, scouts: usize) -> f64 {
    let pilot = (scouts * motion_core::units::GROUP) as f64;
    1.5 * pilot * price * length + 1.5 * scouts as f64 * price * length
}

#[cfg(all(test, any()))] // LIMIT-K: the research patch broke these tests
mod tests;

/// LIMIT-G round 5 research (ZLC_AUTOLATE): whether the run is still changing after the start segment -- the scout's
/// held walks' kinetic temperature (the axes' mean of (ħκ/m)², per walk averaged over its readings) and held share on
/// [L/2, L] against [T − L/2, T], per walk the difference; changing where the walks' mean difference of either is
/// clearly not nought (|mean| > CONFIDENCE·se, se from the walks' spread). Printed.
/// The held share's half of `still_changing`: changing where its change with 2·se passes the population's target.
fn still_changing_held(runs: &[(motion_step::Trajectory, motion_step::Outcome)], length: f64, run_length: f64) -> bool {
    let share = |o: &motion_step::Outcome, a: f64, b: f64| -> Option<f64> {
        let inside: Vec<_> = o.readings.iter().filter(|r| r.t >= a && r.t <= b).collect();
        (!inside.is_empty()).then(|| inside.iter().filter(|r| r.held).count() as f64 / inside.len() as f64)
    };
    let mid = 0.5 * (length + run_length);
    let d: Vec<f64> = runs.iter().filter_map(|(_, o)| Some(share(o, mid, run_length)? - share(o, length, mid)?)).collect();
    let n = d.len() as f64;
    if n < 2.0 {
        return true;
    }
    let m = d.iter().sum::<f64>() / n;
    let se = (d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
    m.abs() + CONFIDENCE * se > motion_core::units::POPULATION_TARGET
}

fn still_changing(runs: &[(motion_step::Trajectory, motion_step::Outcome)], hm: f64, length: f64, run_length: f64) -> bool {
    let window = |o: &motion_step::Outcome, a: f64, b: f64| -> Option<(f64, f64)> {
        let inside: Vec<_> = o.readings.iter().filter(|r| r.t >= a && r.t <= b).collect();
        if inside.is_empty() {
            return None;
        }
        let held = inside.iter().filter(|r| r.held).count() as f64 / inside.len() as f64;
        let k: Vec<f64> = inside.iter().filter(|r| r.held).map(|r| (0..3).map(|i| (hm * r.kappa[i]).powi(2)).sum::<f64>() / 3.0).collect();
        let kin = if k.is_empty() { 0.0 } else { k.iter().sum::<f64>() / k.len() as f64 };
        Some((kin, held))
    };
    let mut d: Vec<(f64, f64)> = Vec::new();
    for (_, o) in runs {
        let mid = 0.5 * (length + run_length);
        if let (Some(a), Some(b)) = (window(o, length, mid), window(o, mid, run_length)) {
            d.push((b.0 - a.0, b.1 - a.1));
        }
    }
    let n = d.len() as f64;
    if n < 2.0 {
        return true;
    }
    let test = |f: &dyn Fn(&(f64, f64)) -> f64| -> (f64, f64) {
        let m = d.iter().map(f).sum::<f64>() / n;
        let var = d.iter().map(|x| (f(x) - m).powi(2)).sum::<f64>() / (n - 1.0);
        (m, (var / n).sqrt())
    };
    let (mk, sk) = test(&|x| x.0);
    let (mh, sh) = test(&|x| x.1);
    // Not changing only where the change with its uncertainty lies clearly within the targets (the account, not nought):
    // the kinetic part against the temperature's target share of the start window's own, the held share against the
    // population's.
    let base = {
        let v: Vec<f64> = runs.iter().filter_map(|(_, o)| window(o, length, 0.5 * (length + run_length))).map(|x| x.0).collect();
        if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 }
    };
    let changing = mk.abs() + CONFIDENCE * sk > motion_core::units::TEMPERATURE_TARGET * base || mh.abs() + CONFIDENCE * sh > motion_core::units::POPULATION_TARGET;
    motion_core::trace::line("select", || format!("run's end: the scout's {} walks, kinetic (ħκ/m)² {base:.3e}, change {mk:.3e} ± {sk:.3e}, held share change {mh:.3e} ± {sh:.3e}: {}", d.len(), if changing { "still changing, the run's end walked" } else { "not changing, no run's-end segment" }));
    changing
}

