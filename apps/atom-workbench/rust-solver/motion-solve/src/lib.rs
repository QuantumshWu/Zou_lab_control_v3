//! motion-solve: the scout, the pilot and the step, the product run, the messages and checkpoints, and the result
//! (spec `18_solve.md`); the pipeline from request to result (`02_pipeline.md`). The adapter
//! `src/motion_adapter.rs` maps `solve`'s messages and result to the protocol (`docs/PLUGIN_PROTOCOL.md`,
//! `..\contract.md` §2).
//!
//! The pipeline (`02_pipeline.md`): validation, the scene and the atom (`setup.rs`); the structural chain; G's model;
//! the reported trap and the run's schedule (`observe.rs`); the ladder and the scout (`scout.rs`), up the chain where G
//! runs away at every start; the selection (`motion_select::select`, or the choice cached for the request without its
//! times; the walks' replays and the targets' floors, `walks.rs`); the chosen model; the pilot (`pilot.rs`); the recheck (`motion_select::recheck`), back to the selection with
//! the rejected P excluded where it fails; the product (`product.rs`); the result (`result.rs`).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

mod checkpoint;
mod looks;
mod messages;
mod observe;
mod pilot;
mod study_stream;
mod product;
mod result;
mod runs;
mod scout;
mod setup;
mod walks;
#[cfg(test)]
mod testkit;
#[cfg(test)]
mod study_alloc;
#[cfg(test)]
#[global_allocator]
static STUDY_ALLOC: study_alloc::StudyAlloc = study_alloc::StudyAlloc;

pub use messages::{Message, Stage};
pub use motion_select::Scouted;
pub use pilot::Settled;
pub use result::{RunRecord, Solution, Totals};
pub use scout::Ladder;

use messages::{Clock, Outbox};
use motion_atom::Request;
use motion_core::units::SEED;
use motion_model::{nodes_made, Model, Node, Retained};
use motion_select::{paths, recheck, select, Chain, Choice, Judgement};
use motion_step::{Fate, Outcome, Trajectory};
use observe::Schedule;
use result::{assemble, notes, Assembly};
use runs::Runner;
use setup::Setup;
use std::collections::HashMap;
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The solve of a request (spec §1): the pipeline of `02_pipeline.md` -- validation, scene and atom, structure and
/// chain, scout, selection, the chosen model, pilot, recheck, product, result. The pipeline runs on a worker thread
/// and its messages reach the caller's thread through a channel, which sends them (§6); a panic of the pipeline is
/// raised again on the caller's thread. Refusals before any trajectory runs carry their reason (§5). Owner: the
/// pipeline's order. Guarantee: bit-for-bit the same result for the same request and seed, whatever the threads;
/// partial results are never withheld. Work: the stages' counted work.
pub fn solve(request: &Request, send: &mut dyn FnMut(Message)) -> Result<Solution, String> {
    let (tx, rx) = channel();
    std::thread::scope(|scope| {
        let worker = scope.spawn(move || pipeline(request, Outbox::new(tx)));
        let mut clock = Clock::new(nodes_made());
        loop {
            match rx.recv_timeout(clock.left()) {
                Ok(message) => {
                    clock.sent(&message);
                    send(message);
                }
                Err(RecvTimeoutError::Timeout) => {
                    if !clock.due() {
                        continue;
                    }
                    if let Some(stage) = clock.resend(nodes_made()) {
                        let message = Message::Stage(stage);
                        clock.sent(&message);
                        send(message);
                    } else {
                        // Nothing to resend: wait another interval; the UI's own timeout catches a stuck worker.
                        clock.last = Instant::now();
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        match worker.join() {
            Ok(result) => result,
            Err(panic) => std::panic::resume_unwind(panic),
        }
    })
}

/// The choices cached in the process by the request without its times (`17_select.md` §4).
fn cache() -> &'static Mutex<HashMap<String, Choice>> {
    static CACHE: OnceLock<Mutex<HashMap<String, Choice>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The cache's key: the request without its times, written out exactly (`{:?}` writes every f64 round-trip).
fn key(request: &Request) -> String {
    let mut r = request.clone();
    r.times_us.clear();
    format!("{r:?}")
}

/// τ_mem of a node for the split's second-order prior (`12_structure_fold.md` §6.4, PLAN_FINAL l.297): the
/// selection's own construction at a node at hand, `paths::memory_at` on the structure's blocks `Model::build` hands
/// in -- one construction, not a second (the audit of 2026-11-25, item 26).
fn memory(node: &Node, blocks: &[Vec<usize>], hbar_over_mass: f64) -> f64 {
    paths::memory_at(node, blocks, hbar_over_mass)
}

/// The milliseconds since an instant (the run record's stage times; decides nothing).
fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// The pipeline on the worker thread (module documentation).
fn pipeline(request: &Request, mut outbox: Outbox) -> Result<Solution, String> {
    motion_core::pin::pin_here();
    let key = key(request);
    let cached = cache().lock().unwrap().get(&key).cloned();
    let mut record = RunRecord::default();
    let started = Instant::now();
    if cached.is_some() {
        outbox.stage(Stage::Select);
    }
    outbox.stage(Stage::Model);
    let (setup, w) = Setup::of(request)?;
    record.stage_work.push(("场景".into(), w.0));
    record.dipole_residual = setup.atom.dipole_residual;
    record.clusters = setup.atom.clusters.iter().map(|c| c.states.clone()).collect();
    let chain = Chain::of(&setup.atom);
    let duration = *request.times_us.last().unwrap();
    let build = |p: &Retained, errors: Option<&[(f64, f64, bool)]>| -> Result<Model, String> {
        let at = |node: &Node, blocks: &[Vec<usize>]| memory(node, blocks, setup.hbar_over_mass);
        Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), p.clone(), errors, duration, &at).map(|(m, _)| m)
    };

    // The scout's model buys no tables: they are bought on the nodes the trajectories walked before (`13_node.md`
    // §2.3), the scout's; its trajectories, the selection's paths, stay on the point fold they ran on.
    let mut level = 0;
    let mut scout_model = build(&chain.models[0], None)?;
    let (reported, _) = setup.reported(&scout_model)?;
    let schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass);
    let (ladder, _) = scout::ladder_of(&setup, &schedule)?;
    // LIMIT_S part 3 (research): ZLC_SEED, another draw of the same request (the measuring entry reads the same on
    // the given model); default the solve's SEED, bit for bit.
    let seed = std::env::var("ZLC_SEED").ok().and_then(|x| x.parse::<u64>().ok()).unwrap_or(SEED);
    let runner = Runner::new(&setup, &schedule, seed, 2.0 * ladder.rungs[ladder.first]);
    record.stage_times_ms.push(("建模".into(), ms(started)));

    // The scout, up the structural chain where G runs away at every start (`17_select.md` §1).
    let t0 = Instant::now();
    let (mut scouted, scout_work) = loop {
        motion_step::mstep_gate(false);
        let scouted = scout::scout(&runner, &scout_model, &ladder, &mut outbox)?;
        if scout::ran_away(&scouted.0.runs) && level + 1 < chain.models.len() {
            motion_core::trace::line("scout", || format!("the model {} runs away at every start: the chain's next ({} of {})", level, level + 1, chain.models.len()));
            level += 1;
            outbox.stage(Stage::Model);
            scout_model = build(&chain.models[level], None)?;
            continue;
        }
        break scouted;
    };
    refuse_if_all_failed(&scouted.runs, &schedule)?;
    record.stage_times_ms.push(("侦察".into(), ms(t0)));
    record.stage_work.push(("侦察".into(), scout_work.0));
    // The tables are bought on the scout's walked nodes (`Scouted::walked`, reduced in trajectory order; 13 §2.3,
    // §2.4), once per model that runs trajectories, between batches; where they cannot be bought the model keeps the
    // point fold (`Model::buy`).
    let walked = scouted.walked.clone();
    let tabled = |mut model: Model| -> Result<Model, String> {
        model.buy(&walked)?;
        Ok(model)
    };
    // G buys after the scout and keeps them (18 §2); the scout's trajectories ran before, on the point fold, so their
    // replays take the copy of G made before the purchase (`Replays::before`), the top-ups' the bought G.
    let g_bought = tabled(scout_model.clone())?;
    let chain = Chain { models: chain.models[level..].to_vec() };

    let mut exclude: Vec<Retained> = Vec::new();
    let mut top_up = scout::ScoutTopUp { runner: &runner, model: &g_bought, done: 0 };
    let scout_runs = scouted.runs.clone();
    let mut scout_walks = walks::Replays { runner: &runner, model: &g_bought, before: Some(&scout_model), ladder: &ladder, runs: &scout_runs, walked: &walked, cache: Default::default() };
    let floors = walks::floors(&scouted.runs, &schedule, setup.hbar_over_mass);
    let (choice, model, settled) = loop {
        let t1 = Instant::now();
        let choice = match (&cached, exclude.is_empty()) {
            (Some(c), true) => c.clone(),
            _ => {
                outbox.restage(Stage::Select);
                // The selection's candidates walk the paths on the point fold and buy no tables (18 §2); one
                // that runs a short scout buys on its copy first (`Walks::scout_cost`).
                let candidate = |p: &Retained| build(p, None);
                // LIMIT_S research (`ZLC_MSTEP_AFTER=select`): the selection on the existing step
                motion_step::mstep_gate(false);
                let (choice, w) = select(&mut scouted, &chain, &exclude, &candidate, &mut top_up, &mut scout_walks, &floors)?;
                record.stage_work.push(("选态".into(), w.0));
                choice
            }
        };
        record.stage_times_ms.push(("选态".into(), ms(t1)));
        let errors = drop_readings(&choice, &setup, &schedule, &scouted.runs);
        let is_g = &choice.p == scout_model.retained();
        let model = if is_g {
            g_bought.clone()
        } else {
            outbox.stage(Stage::Model);
            tabled(build(&choice.p, Some(&errors))?)?
        };
        let t2 = Instant::now();
        motion_step::mstep_gate(true);
        let (settled, w) = pilot::pilot(&runner, &model, is_g, &ladder, &scouted, &choice, &mut outbox)?;
        record.stage_times_ms.push(("先导".into(), ms(t2)));
        record.stage_work.push(("先导".into(), w.0));
        let pilot_walks = walks::Replays { runner: &runner, model: &model, before: None, ladder: &ladder, runs: &settled.runs, walked: &walked, cache: Default::default() };
        let (rechecked, w) = recheck(&choice, &settled.runs, &pilot_walks)?;
        if rechecked.done {
            record.stage_work.push(("复判".into(), w.0));
        }
        if rechecked.done {
            record.recheck = Some((rechecked.before.clone(), rechecked.after.clone()));
            motion_core::trace::line("recheck", || format!("{:?} on the pilot's {} trajectories", rechecked.judgement, settled.runs.len()));
            if rechecked.judgement != Judgement::Complete {
                record.events.push(format!("复判不过：改选模型（排除显式 {} 个态的候选）", choice.p.states.len()));
                exclude.push(choice.p.clone());
                continue;
            }
            let mut choice = choice;
            choice.accounts = rechecked.after;
            break (choice, model, settled);
        }
        break (choice, model, settled);
    };
    record.top_ups = top_up.done;
    cache().lock().unwrap().insert(key, choice.clone());

    record.dropped = Some((model.structure().dropped_bound.prefix.clone(), model.structure().dropped_bound.y, model.structure().dropped_bound.distance(schedule.end)));
    record.split = Some(model.split().record.clone());
    record.tables = model.tables().map(|plan| plan.record());
    record.class_spreads = model.classes().iter().map(|c| c.spread).collect();
    record.slow_set = choice.p.states.clone();
    record.candidates = candidates(&choice);
    let explicit = choice.p.states.len();
    let method = format!(
        "半经典 3D：经典质点加条件内态；显式 {explicit} 个态（{} 个激发态）；步长 {} µs",
        explicit - motion_atom::GROUND.min(explicit),
        settled.tau
    );
    let mut assembly = Assembly { method, notes: Vec::new(), record: record.clone() };
    assembly.notes = notes(&record);

    let t3 = Instant::now();
    let (run, w) = product::product(&runner, &model, &settled, &choice, &assembly, &mut outbox)?;
    refuse_if_all_failed(&run.runs, &schedule)?;
    if let Some(event) = failures(&run.runs) {
        assembly.record.events.push(event);
    }
    assembly.record.stage_times_ms.push(("正式运行".into(), ms(t3)));
    assembly.record.stage_work.push(("正式运行".into(), w.0));
    assembly.notes = notes(&assembly.record);
    let mut solution = assemble(&setup, &schedule, &assembly, &run.runs, &run.outputs, &run.ledger, settled.tau);
    solution.method = format!("{}；{} 条轨迹", solution.method, solution.trajectories);
    Ok(solution)
}

/// The drop tier's readings (`DropBound::choose`): per quantity under a target at the last output, (its target E,
/// the selection's A, whether it is the temperature), A and E in one unit -- the temperature's as shares of T, its
/// target δT/T and A/T. The targets are read on the scout's trajectories at the last output (the estimates there, the
/// floors by `looks::Scales`); a quantity the selection gives no A for is left out, its error not measured (the ledger
/// flags it). Work: the scout outputs' estimates, not counted into a decision.
fn drop_readings(choice: &Choice, setup: &Setup, schedule: &Schedule, scout_runs: &[(Trajectory, Outcome)]) -> Vec<(f64, f64, bool)> {
    let k = schedule.times.len() - 1;
    let (outs, _) = observe::outputs(setup, schedule, scout_runs);
    let scales = looks::Scales::of(observe::photon_k2(scout_runs), schedule.context.trap_frequencies, setup.hbar_over_mass);
    let errors = choice.at(schedule.times[k]);
    let mut readings = Vec::new();
    for (q, e, target) in looks::quantities(&outs[k], schedule.halves[k], &scales) {
        let Some(a) = looks::model_error(&errors, q) else { continue };
        if q == motion_stats::Quantity::Temperature {
            if e.value > 0.0 {
                readings.push((target / e.value, a / e.value, true));
            }
        } else {
            readings.push((target, a, false));
        }
    }
    readings
}

/// The selection's candidates for the run record (`20_ownership.md` §3): their explicit clusters, verdict and work; a
/// candidate whose model could not be built (`Choice::failures`) carries why in its verdict, the others nothing more.
fn candidates(choice: &Choice) -> Vec<(Vec<usize>, String, f64)> {
    choice
        .record
        .iter()
        .map(|(c, j, w)| {
            let verdict = match choice.failures.iter().find(|(p, _)| *p == c.p) {
                Some((_, why)) => format!("{j:?}（模型建不成：{why}）"),
                None => format!("{j:?}"),
            };
            (c.clusters.clone(), verdict, w.0)
        })
        .collect()
}

/// The refusal where every trajectory failed before the first output after t = 0 (`18_solve.md` §5), with the
/// reasons they ended.
fn refuse_if_all_failed(runs: &[(Trajectory, Outcome)], schedule: &Schedule) -> Result<(), String> {
    let first = schedule.times.iter().copied().find(|&t| t > 0.0).unwrap_or(schedule.end);
    let mut reasons: Vec<&str> = Vec::new();
    for (_, o) in runs {
        match &o.fate {
            Fate::Failed { t, reason } if *t < first => {
                if !reasons.contains(&reason.as_str()) {
                    reasons.push(reason);
                }
            }
            _ => return Ok(()),
        }
    }
    if runs.is_empty() {
        return Ok(());
    }
    Err(format!("全部轨迹在第一个输出（t = {first} µs）之前失败：{}", reasons.join("；")))
}

/// The journal event of the failed trajectories: their count and earliest end (`20_ownership.md` §3), none without.
fn failures(runs: &[(Trajectory, Outcome)]) -> Option<String> {
    let failed: Vec<f64> = runs.iter().filter_map(|(_, o)| if let Fate::Failed { t, .. } = o.fate { Some(t) } else { None }).collect();
    let earliest = failed.iter().copied().fold(f64::INFINITY, f64::min);
    (!failed.is_empty()).then(|| format!("{} 条轨迹失败，最早在 t = {earliest} µs", failed.len()))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod measure;
