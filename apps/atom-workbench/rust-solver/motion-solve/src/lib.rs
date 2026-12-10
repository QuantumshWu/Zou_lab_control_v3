//! motion-solve: the run of the 8-state model from request to result (`FINAL_8state_pipeline.md` §2; spec
//! `18_solve.md`). The adapter `src/adapter.rs` maps `solve`'s messages and result to the protocol
//! (`docs/PLUGIN_PROTOCOL.md`, `..\contract.md` §2).
//!
//! The pipeline (FINAL §2): validation, the scene and the atom (`setup.rs`); G, the 8 ground states with every excited
//! state folded at second order (`motion_model::Model::build`); the reported trap and the run's schedule
//! (`observe.rs`); the ladder; the wide tables, bought on the reach's bound (`Walked::bound`); the scout on them
//! (`scout.rs`); the tables bought on the scout's walked nodes, the wide ones behind them (`Model::buy`); the pilot (`pilot.rs`), the rows' model error read against the 32-state model on the
//! trajectories of the level it stands on
//! (`model_error.rs`, FINAL §2.7); the product (`product.rs`); the result (`result.rs`). Every stage reads its
//! trajectories through one reading path (`tally.rs`, FINAL §2.5).
//!
//! The public surface is what is re-exported here (`03_engineering.md` §1).

use motion_core::smaller;
mod checkpoint;
mod held;
mod looks;
mod messages;
mod model_error;
mod observe;
mod pilot;
mod product;
mod result;
mod runs;
mod scout;
mod setup;
mod slope;
mod tally;
mod threads;
#[cfg(test)]
mod testkit;

pub use messages::{Event, Message, Round, Stage};
pub use pilot::Settled;
pub use result::{LongMean, RunRecord, Solution, Totals};
pub use scout::{Ladder, Scouted};
pub use setup::tweezer_trap;

use messages::{Clock, Outbox};
use motion_atom::{Request, GROUND};
use motion_core::units::SEED;
use motion_model::{Model, Retained, Walked};
use motion_step::{Fate, Outcome, Trajectory};
use observe::Schedule;
use result::{assemble, notes, Assembly};
use runs::Runner;
use setup::Setup;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, RecvTimeoutError};
use std::time::Instant;

/// The solve of a request (spec §1): the pipeline of the module documentation at the run's seed `SEED`. The pipeline
/// runs on a thread of its own, entering the solve's pools where it works in parallel (`threads`, FINAL §2.11), and
/// its messages reach the caller's thread through a channel, which sends them (§6); a panic of the pipeline is
/// raised again on the caller's thread. Refusals before any trajectory runs carry their reason (§5). Guarantee:
/// bit-for-bit the same result for the same request, whatever the threads; partial results are never withheld. Work: the stages' counted work.
pub fn solve(request: &Request, send: &mut dyn FnMut(Message)) -> Result<Solution, String> {
    solve_seeded(request, SEED, send)
}

/// `solve` at the seed `seed` (the measurement entry draws the same request again with another seed): a batch of
/// one point.
pub(crate) fn solve_seeded(request: &Request, seed: u64, send: &mut dyn FnMut(Message)) -> Result<Solution, String> {
    let mut ended = None;
    batch_seeded(std::slice::from_ref(request), seed, &mut |_, event| match event {
        Event::Message(message) => send(message),
        Event::Ended(result) => ended = Some(result),
    });
    ended.expect("a point ends")
}

/// The solves of a batch of requests (spec §9), each `solve`'s own: `send` is told each point's messages with its
/// place in `requests`, then its end (`Event::Ended`, the point's last event) as soon as that point is done. The
/// points run side by side, the earlier first (`threads`): a point's trajectories take the cores the points before
/// it leave -- the stretches that few threads can work on (their models, tables, readings) and the tails of their
/// runs --, so the points end one after another in their order. Guarantee: every point's result bit for bit that of
/// `solve` on its request alone, whatever the batch, its order and the threads; a panic of a point's pipeline is
/// raised again on the caller's thread once the others have ended. Work: the points' own.
pub fn solve_batch(requests: &[Request], send: &mut dyn FnMut(usize, Event)) {
    batch_seeded(requests, SEED, send)
}

/// `solve_batch` at the seed `seed`. At most as many points are under way at once as there are workers -- a point
/// more could not be worked on, and would only hold its models and trajectories in memory --, taken in the
/// requests' order; which points share the cores changes none of their results.
pub(crate) fn batch_seeded(requests: &[Request], seed: u64, send: &mut dyn FnMut(usize, Event)) {
    let (tx, rx) = channel();
    let next = AtomicUsize::new(0);
    let paces: Vec<std::sync::Arc<messages::Pace>> = requests.iter().map(|_| Default::default()).collect();
    let paces = &paces;
    let board = std::sync::Arc::new(threads::Board::new(requests.len()));
    std::thread::scope(|scope| {
        let lanes: Vec<_> = (0..requests.len().min(threads::workers()))
            .map(|_| {
                let (tx, next, board) = (tx.clone(), &next, &board);
                scope.spawn(move || loop {
                    let point = next.fetch_add(1, Ordering::Relaxed);
                    let Some(request) = requests.get(point) else { break };
                    // The pipeline on this lane, outside the pool, entering it where it works in parallel (`threads`).
                    let seat = threads::Seat::new(board.clone(), point);
                    let outbox = Outbox::new(point, tx.clone(), paces[point].clone());
                    let result = seat.seated(|| pipeline(request, seed, outbox));
                    let _ = tx.send((point, Event::Ended(result)));
                })
            })
            .collect();
        drop(tx);
        // Each point's clock, from its first message on. The points under way are looked at once a `ROUND` at least,
        // and after every message: each one's round sent where it changed (`messages`, the round).
        let mut clocks: Vec<Option<Clock>> = vec![None; requests.len()];
        loop {
            let alive = clocks.iter().flatten().map(Clock::left).min().unwrap_or(motion_core::units::ALIVE);
            let left = alive.min(messages::ROUND);
            match rx.recv_timeout(left) {
                Ok((point, Event::Message(message))) => {
                    clocks[point].get_or_insert_with(|| Clock::new(messages::evidence())).sent(&message);
                    send(point, Event::Message(message));
                }
                Ok((point, ended)) => {
                    clocks[point] = None;
                    send(point, ended);
                }
                Err(RecvTimeoutError::Timeout) => {
                    for (point, clock) in clocks.iter_mut().enumerate() {
                        let Some(clock) = clock.as_mut().filter(|c| c.due()) else { continue };
                        if let Some(stage) = clock.resend(messages::evidence()) {
                            let message = paces[point].round().map_or(Message::Stage(stage), |round| Message::Round(stage, round));
                            clock.sent(&message);
                            send(point, Event::Message(message));
                        } else {
                            // Nothing to resend: wait another interval; the UI's own timeout catches a stuck worker.
                            clock.last = Instant::now();
                        }
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
            let now = Instant::now();
            for (point, clock) in clocks.iter_mut().enumerate() {
                let Some(clock) = clock.as_mut() else { continue };
                if let Some((stage, round)) = clock.round_due(paces[point].round(), now) {
                    let message = Message::Round(stage, round);
                    clock.sent(&message);
                    send(point, Event::Message(message));
                }
            }
        }
        for lane in lanes {
            if let Err(panic) = lane.join() {
                std::panic::resume_unwind(panic);
            }
        }
    })
}

/// G's retained states: the 8 ground states, every excited state folded (FINAL §2.1).
fn ground_model() -> Retained {
    Retained { states: (0..GROUND).collect() }
}

/// G built for the request (FINAL §2.1). Work: the build's, not returned.
fn build_g(setup: &Setup, duration: f64) -> Result<Model, String> {
    Model::build(setup.scene.clone(), setup.atom.clone(), setup.tweezer.clone(), ground_model(), duration).map(|(m, _)| m)
}

/// The groups of a request's shown rows whose sums are read as derived quantities (`motion_stats::Quantity::Group`,
/// in this order): the F manifolds -- per manifold and F the rows of its states --, named `F:<manifold>:<F>`, and
/// the excited states together, `F:excited`; a label that names no level is in none. Readers: the solve (`Schedule::groups`) and the adapter's F groups.
pub fn row_groups(states: &[String]) -> Vec<(String, Vec<usize>)> {
    let mut grouped = std::collections::BTreeMap::<String, Vec<usize>>::new();
    for (i, label) in states.iter().enumerate() {
        if let Ok(level) = motion_atom::Level::parse(label) {
            grouped.entry(format!("F:{}:{}", label.split('-').next().unwrap_or(""), level.f)).or_default().push(i);
            if !level.is_ground() {
                grouped.entry("F:excited".into()).or_default().push(i);
            }
        }
    }
    grouped.into_iter().collect()
}

/// The milliseconds since an instant (the run record's stage times; decides nothing).
fn ms(since: Instant) -> f64 {
    since.elapsed().as_secs_f64() * 1e3
}

/// The pipeline on its lane thread (module documentation).
fn pipeline(request: &Request, seed: u64, mut outbox: Outbox) -> Result<Solution, String> {
    if request.temperature_uk.is_none() {
        return held::pipeline(request, outbox);
    }
    let mut record = RunRecord::default();
    let started = Instant::now();
    outbox.stage(Stage::Model);
    let (setup, w) = Setup::of(request)?;
    record.stage_work.push(("场景".into(), w.0));
    record.dipole_residual = setup.atom.dipole_residual;
    record.clusters = setup.atom.clusters.iter().map(|c| c.states.clone()).collect();
    let duration = *request.times_us.last().unwrap();
    let mut g = build_g(&setup, duration)?;
    // The wide tables (13 §2.3): bought before any node is walked, on the reach's bound -- the escape momentum, s from 0
    // -- so the scout's nodes are read off tables, and later every node the scout's tables do not cover. Where they cannot
    // be bought the scout runs on the point fold, and the run says so (a journal event: the result's notes). The purchase
    // reads the model alone, and so does the reported trap (the RS point's, not the tables'): the two run side by side,
    // the tables attached after.
    let (wide, reported) = threads::par(|| {
        rayon::join(
            || {
                let t1 = Instant::now();
                (g.purchase(&Walked::bound(g.reach().kappa_escape)), t1.elapsed())
            },
            || setup.reported(&g),
        )
    });
    let (reported, _) = reported?;
    let (wide, bought) = wide;
    let wide = wide.map(|p| g.attach(p)).unwrap_or_else(|why| {
        record.events.push(format!("宽节点表买不成（{why}）：侦察每一步在点上直接折叠"));
        motion_core::Work(0.0)
    });
    let mut schedule = Schedule::new(&request.times_us, &reported, setup.hbar_over_mass, setup.atom.recoil_wave_number()?);
    schedule.groups = row_groups(&request.states).into_iter().map(|(_, members)| members).collect();
    // T's ceiling (`looks::settled`): the held atoms' kinetic energy is at most the trap's depth K_max = ½(ħ/m)κ_esc²,
    // the ledger's strict bounds' (`product`).
    schedule.scales.ceiling = motion_core::units::held_ceiling(0.5 * setup.hbar_over_mass * g.reach().kappa_escape.powi(2));
    let (ladder, _) = scout::ladder_of(&setup, &schedule)?;
    let runner = Runner::new(&setup, &schedule, seed, 2.0 * ladder.rungs[ladder.first]).paced(outbox.pace().clone());
    record.stage_times_ms.push(("建模".into(), ms(started) - bought.as_secs_f64() * 1e3));

    // F, the model error's 32-state model (and U, G not split, where G splits), is a function of the setup alone: built on its own thread beside the scout
    // and the purchase (each of which runs on the pool), and handed to the pilot.
    let splits = g.split().split;
    let (model, scouted, f) = std::thread::scope(|scope| -> Result<_, String> {
        let f = scope.spawn(|| model_error::build_compared(&setup, duration, splits));
        let t0 = Instant::now();
        let (scouted, w) = scout::scout(&runner, &g, &ladder, &mut outbox)?;
        refuse_if_all_failed(&scouted.runs, &schedule)?;
        record.stage_times_ms.push(("侦察".into(), ms(t0)));
        record.stage_work.push(("侦察".into(), w.0));

        // The tables are bought on the scout's walked nodes (`Scouted::walked`, reduced in trajectory order; 13 §2.3,
        // §2.4), the wide ones behind them for the nodes below their least s; where they cannot be bought -- a fold
        // failing at one of the purchase's points included -- the model keeps the wide tables (or the point fold, the same
        // expression at each step's point, FINAL §2.3), and the run says so (a journal event: the result's notes). The
        // stage's time and work are both purchases'.
        let t1 = Instant::now();
        let mut model = g;
        let w = threads::par(|| model.buy(&scouted.walked)).unwrap_or_else(|why| {
            record.events.push(format!("节点表买不成（{why}）：表外的节点在点上直接折叠（同一个式子，不查表）"));
            motion_core::Work(0.0)
        });
        record.stage_times_ms.push(("买表".into(), (t1.elapsed() + bought).as_secs_f64() * 1e3));
        record.stage_work.push(("买表".into(), w.0 + wide.0));
        let f = f.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
        Ok((model, scouted, f))
    })?;

    let t2 = Instant::now();
    let (mut settled, errors, looked, w) = pilot::pilot(&runner, &model, &ladder, &scouted, f, &mut outbox)?;
    record.stage_times_ms.push(("先导".into(), ms(t2)));
    record.stage_work.push(("先导".into(), w.0));

    record.dropped = Some((model.structure().dropped_bound.prefix.clone(), model.structure().dropped_bound.y, model.structure().dropped_bound.distance(schedule.end)));
    record.split = Some(model.split().record.clone());
    record.tables = model.all_tables().iter().map(|plan| plan.record()).collect();
    record.class_spreads = model.classes().iter().map(|c| c.spread).collect();
    let method = format!("半经典 3D；{GROUND} 个基态，激发态二阶折叠；步长 {} µs", settled.tau);
    let mut assembly = Assembly { method, notes: Vec::new(), record: record.clone() };
    assembly.notes = notes(&record);

    let t3 = Instant::now();
    let (run, w) = product::product(&runner, &model, &mut settled, looked, &errors, &assembly, &mut outbox)?;
    refuse_if_all_failed(&run.tally.runs, &schedule)?;
    if let Some(event) = failures(&run.tally.runs) {
        assembly.record.events.push(event);
    }
    assembly.record.stage_times_ms.push(("正式运行".into(), ms(t3)));
    assembly.record.stage_work.push(("正式运行".into(), w.0));
    assembly.record.tables = model.all_tables().iter().map(|plan| plan.record()).collect();
    assembly.notes = notes(&assembly.record);
    assembly.notes.extend(result::account_notes(&run.ledger, &errors));
    let mut solution = assemble(&setup, &schedule, &assembly, &run.tally, &run.outputs, &run.ledger, settled.tau);
    solution.approximations.reported = product::reported(&schedule, &product::Accounting { model: &model, errors: Some(&errors), settled: Some(&settled) }, &run.tally, &run.outputs, setup.hbar_over_mass);
    solution.method = format!("{}；{} 条轨迹", solution.method, solution.trajectories);
    Ok(solution)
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
    let earliest = failed.iter().copied().fold(f64::INFINITY, smaller);
    (!failed.is_empty()).then(|| format!("{} 条轨迹失败，最早在 t = {earliest} µs", failed.len()))
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod measure;
