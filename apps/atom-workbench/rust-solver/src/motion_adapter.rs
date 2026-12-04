//! The protocol bridge to the 3D motion solver (`motion_solve`): an rb87-full/2 request whose model carries the motion
//! block (src/full-master-model.ts `MotionModel`), mapped by `motion_atom::Request::from_native` (the one JSON → request
//! mapping and its checks), solved on the CPU, the solution returned in the one result contract (contract §2.2), every checkpoint
//! streamed first, and beside them every stage of the solve's pipeline (`stage`).
//!
//! # Device
//! Only the CPU solver exists (SPEC §0, §9). `options.device` is read ("gpu" when absent); every solve runs on the CPU,
//! the result says device "cpu", and a request for the GPU carries `deviceNote` (`GPU_ABSENT`).
//!
//! # Result contract
//! `states`, `timesUs`, `populations` (the rows P_s = E[held·ρ_s], the probability of being held and in each state --
//! FINAL §2.6, the solve's own rows, what its ledger books --, each row projected onto {P ≥ 0, ΣP = 1 − L} as the
//! population core's are onto the simplex, so the states and the loss add up to one; the app shows them as they are),
//! `populationAccuracy` against the method's own target (`POPULATION_TARGET`: each sample's total estimated
//! error, the solve's `estimated_errors` -- the whole account the stop takes, FINAL §2.8 --, grown by its row's
//! projection, null where it is unread; the samples whose error so grown exceeds the target `beyond`, those unread
//! `unread`, either making the state partial, with `reason`; the state is the whole run's (FINAL §2.5, §2.8), so an
//! output where the total T, the mean velocity or the push is beyond its target or unread makes it partial as well,
//! its `reason` saying so -- `motion_short`), `diagnostics` (`engine`, `traceError` -- |ΣP + L − 1| -- and
//! `initialStateError` of the rows before the projection, `elapsedMs`, `method`, `device`, `deviceNote`,
//! `approximations`: the ledger -- `totals`, `items`, `flagged` (what is beyond its target, any quantity), `hints` (what
//! the result cannot judge or holds otherwise), `note` --, and on a checkpoint `estimatedRemainingMs`), and `motion`,
//! read by `readMotionResult` in src/solver-types.ts: per lab axis T and its statistical interval (null where fewer
//! than two groups read it; the interval for the reference scripts alone, motion-solve/refs/check.mjs -- the app
//! shows a lab axis's T with no error, under no target), the mean velocity and n̄; T_total and its total error; the mean velocity's total error and
//! target and the push (the held atoms' mean acceleration over T's window, motion_stats::estimate, the push) with its
//! total error and target, per lab axis (m/s, m/s²; a total error null where it has no look or the look is unread,
//! and no push at t = 0); the trap's frequencies; the loss; `classical`; the momentum and position distributions (an
//! output with no atom held left out of their `samples`); the trajectories and the run's step. A held atoms' value
//! with no estimate -- T, T_total, the mean velocity and the push with fewer than two atoms held, n̄ with none -- is
//! null with its error, never zero or the value before (the ledger's hints name those outputs). The ledger's totals
//! (`motion_solve::Totals`) hold the populations' (absolute), T's (relative to T), the mean velocity's (m/s) and the
//! push's (m/s², the solve's µm/µs² times `PUSH_MPS2`), as before the new solver, each null where no look of its kind
//! has a number. The result's notes
//! (`Solution::notes`: the model's range of validity and the run record's items for the user) follow the ledger's
//! `note`; the run record itself (`Solution::record`) goes to stderr, the lane's log, once per solve -- it is no part
//! of the result. Every output but the loss and the rows describes the atom still held.
use crate::{lattice_core_adapter, Device, Model, Options};
use motion_atom::{Request, STATES};
use motion_core::units::{MOST_TRAJECTORIES, POPULATION_TARGET};
use motion_solve::{self as engine, Message, Solution, Stage, Totals};
use motion_stats::{Distributions, Ledger, Total};
use atom_population_core::lattice::accuracy;
use atom_population_core::lattice::pipeline;
use serde_json::{json, Value};
use std::time::Instant;

const ENGINE: &str = "rust-motion-8state";
const AXES: [&str; 3] = ["x", "y", "z"];
/// Why a request for the GPU runs on the CPU (SPEC §9).
pub const GPU_ABSENT: &str = "GPU 计算尚未提供：本次在 CPU 上计算";

/// m/s² of 1 µm/µs², the solve's unit of the push.
const PUSH_MPS2: f64 = 1e6;
/// A push per output and axis (µm/µs²) in m/s², none where none.
fn in_mps2(values: &[[Option<f64>; 3]]) -> Vec<[Option<f64>; 3]> {
    values.iter().map(|v| v.map(|x| x.map(|x| PUSH_MPS2 * x))).collect()
}
fn per_axis<T: serde::Serialize + Copy>(values: &[[T; 3]]) -> Value {
    json!(AXES.iter().enumerate().map(|(a, name)| (name.to_string(), json!(values.iter().map(|v| v[a]).collect::<Vec<T>>()))).collect::<serde_json::Map<String, Value>>())
}
fn distributions(d: &[Distributions; 3], grid: &str) -> Value {
    json!(AXES.iter().zip(d).map(|(name, x)| (name.to_string(), json!({grid: x.grid, "samples": x.samples, "probabilities": x.probabilities}))).collect::<serde_json::Map<String, Value>>())
}
/// The ledger in the contract's shape, its totals the solution's (`Totals`), its flag and its hints, and its note
/// followed by the result's notes.
fn approximations(ledger: &Ledger, totals: &Totals, notes: &[String]) -> Value {
    // A kind with no total (no look of it has a number) is null, never a stand-in.
    let total = |t: Option<Total>| t.map_or(Value::Null, |t| json!({"error": t.error, "target": t.target}));
    // The push in m/s² (the solve's µm/µs², 10⁶ m/s²).
    let push = totals.push.map(|p| Total { error: PUSH_MPS2 * p.error, target: PUSH_MPS2 * p.target });
    let mut out = json!({"totals": {"population": total(totals.population), "temperature": total(totals.temperature), "velocity": total(totals.velocity), "push": total(push)},
        "items": ledger.items.iter().map(|i| json!({"label": i.label, "estimate": i.estimate, "action": i.action})).collect::<Vec<_>>()});
    if let Some(reason) = &ledger.flagged {
        out["flagged"] = json!(reason);
    }
    if !ledger.hints.is_empty() {
        out["hints"] = json!(ledger.hints);
    }
    // One sentence after another: each ends with its own full stop (a note written without one gets it).
    let note: String = ledger.note.iter().chain(notes).map(|n| if n.ends_with('。') { n.clone() } else { format!("{n}。") }).collect();
    if !note.is_empty() {
        out["note"] = json!(note);
    }
    out
}

/// The result in the one contract; `remaining` marks a streamed checkpoint, with the solve's estimate of the wall time left
/// (ms) where it has one; `gpu` that the GPU was asked for.
fn result(request: &Request, initial: &[f64], solution: &Solution, groups: &[lattice_core_adapter::Group], remaining: Option<Option<f64>>, gpu: bool, started: Instant) -> Result<Value, String> {
    let times = &request.times_us;
    let rows = &solution.populations;
    let loss = &solution.loss_probability;
    if rows.len() != times.len() || rows.iter().any(|row| row.iter().any(|x| !x.is_finite())) {
        return Err("算出的布居不是有限数（每个时刻应有 32 个态的布居）".into());
    }
    if solution.estimated_errors.len() != times.len() || loss.len() != times.len() || solution.estimated_errors.iter().flatten().chain(loss).any(|x| !x.is_finite()) {
        return Err("算出的估计误差或丢失概率不是有限数".into());
    }
    // The trace gate checks the engine's rows as they are, with the loss (ΣP + L = 1): a systematic trace error still
    // fails. The initial state's check reads the 32 states alone.
    let whole: Vec<Vec<f64>> = rows.iter().zip(loss).map(|(row, &l)| row.iter().copied().chain([l]).collect()).collect();
    let (trace, initial_error) = lattice_core_adapter::row_errors(&whole, initial)?;
    // Published: each row projected onto {P ≥ 0, ΣP = 1 − L}, the projection's change (over the states and the groups)
    // added to that sample's error, as the population core's rows are; an unread sample's error stays unread.
    let indices: Vec<Vec<usize>> = groups.iter().map(|g| g.indices.clone()).collect();
    let mut errors = solution.estimated_errors.clone();
    let populations: Vec<Vec<f64>> = rows
        .iter()
        .zip(loss)
        .zip(&mut errors)
        .map(|((row, &l), error)| {
            let projected = pipeline::simplex_of(row, 1.0 - l);
            if let Some(e) = error.as_mut() {
                *e += accuracy::metric(row, &projected, &indices);
            }
            projected
        })
        .collect();
    let estimated = errors.iter().flatten().fold(0_f64, |a, &b| a.max(b));
    // The state: within where every sample's error -- the whole account, the stop's one number -- is a number within
    // the target; beyond those above it, unread those without one (FINAL §2.8).
    let beyond: Vec<usize> = (0..errors.len()).filter(|&k| errors[k].is_some_and(|e| e > POPULATION_TARGET)).collect();
    let unread: Vec<usize> = (0..errors.len()).filter(|&k| errors[k].is_none()).collect();
    // The whole run's state (FINAL §2.5, §2.8): partial too where a held atoms' quantity under a target -- the total T,
    // the mean velocity, the push -- has a look beyond its target or with no number (unread, or no estimate at all);
    // those outputs, their words in the ledger's flag and hints. The rows and the loss are the samples' above.
    let short = motion_short(&solution.approximations);
    let converged = beyond.is_empty() && unread.is_empty() && short.is_empty();
    let mut result = json!({"states": request.states, "timesUs": times, "populations": populations,
        "populationAccuracy": {"status": if converged {"estimated-converged"} else {"estimated-partial"}, "requestedTolerance": POPULATION_TARGET,
            "sampleErrors": errors, "estimatedMaximumError": estimated,
            "scope": {"states": STATES, "samples": times.len(), "groups": groups.iter().map(|g| &g.name).collect::<Vec<_>>()}},
        "diagnostics": {"engine": ENGINE, "traceError": trace, "initialStateError": initial_error, "elapsedMs": started.elapsed().as_secs_f64() * 1000.,
            "method": solution.method, "device": "cpu", "approximations": approximations(&solution.approximations, &solution.totals, &solution.notes)},
        "motion": {"axis": "3d", "temperatureUK": per_axis(&solution.temperature_uk), "temperatureErrorUK": per_axis(&solution.temperature_errors_uk),
            "temperatureTotalUK": solution.temperature_total_uk, "temperatureTotalErrorUK": solution.temperature_total_errors_uk,
            "meanVelocityMps": per_axis(&solution.mean_velocity_mps), "meanOccupation": per_axis(&solution.mean_occupation),
            "meanVelocityErrorMps": per_axis(&solution.mean_velocity_errors_mps), "meanVelocityTargetMps": per_axis(&solution.mean_velocity_targets_mps),
            "pushMps2": per_axis(&in_mps2(&solution.push)), "pushErrorMps2": per_axis(&in_mps2(&solution.push_errors)), "pushTargetMps2": per_axis(&in_mps2(&solution.push_targets)),
            "trapFrequencyKHz": json!({"x": solution.trap_frequency_khz[0], "y": solution.trap_frequency_khz[1], "z": solution.trap_frequency_khz[2]}),
            "lossProbability": solution.loss_probability, "classical": solution.classical.iter().map(|axes| axes.iter().all(|&inside| inside)).collect::<Vec<bool>>(),
            "momentum": distributions(&solution.velocity, "velocitiesMps"), "position": distributions(&solution.position, "positionsUm"),
            "trajectories": solution.trajectories, "timeStepUs": solution.time_step_us}});
    if gpu {
        result["diagnostics"]["deviceNote"] = json!(GPU_ABSENT);
    }
    if !beyond.is_empty() {
        result["populationAccuracy"]["beyond"] = json!(beyond);
    }
    if !unread.is_empty() {
        result["populationAccuracy"]["unread"] = json!(unread);
    }
    if !converged {
        result["populationAccuracy"]["reason"] = json!(reason(times, &errors, &beyond, &unread, &short, solution.trajectories));
    }
    if let Some(remaining) = remaining {
        result["progress"] = json!(true);
        if let Some(ms) = remaining.filter(|ms| ms.is_finite()) {
            result["diagnostics"]["estimatedRemainingMs"] = json!(ms.max(0.));
        }
    }
    Ok(result)
}

/// The outputs, increasing, where a held atoms' quantity under a target (the total T, the mean velocity, the push) has
/// a look whose whole account is not a number within its target: beyond it, unread, or with no estimate (FINAL §2.5
/// line 92, §2.8: none of them is within, none taken as zero).
fn motion_short(ledger: &Ledger) -> Vec<usize> {
    use motion_stats::Quantity;
    let mut at: Vec<usize> = ledger
        .looks()
        .iter()
        .filter(|l| matches!(l.quantity, Quantity::Temperature | Quantity::Velocity(_) | Quantity::Push(_)))
        .filter(|l| !(l.account.total() <= l.account.target))
        .map(|l| l.output)
        .collect();
    at.sort_unstable();
    at.dedup();
    at
}

/// Why the result is partial (contract §2.3): the worst sample beyond the target, by how much and, at the trajectory
/// cap, that no more trajectories were run; else the samples whose error is unread; then the outputs where the
/// temperature, the mean velocity or the push is beyond its target or unread (`motion_short`; the ledger's flag and
/// hints say which and why).
fn reason(times: &[f64], errors: &[Option<f64>], beyond: &[usize], unread: &[usize], short: &[usize], trajectories: u64) -> String {
    let rows = match beyond.iter().copied().max_by(|&a, &b| errors[a].unwrap_or(0.0).total_cmp(&errors[b].unwrap_or(0.0))) {
        Some(k) => {
            let ratio = errors[k].unwrap_or(f64::NAN) / POPULATION_TARGET;
            let capped = if trajectories >= MOST_TRAJECTORIES { format!("；轨迹数已达上限 {MOST_TRAJECTORIES}") } else { String::new() };
            Some(format!("t = {} µs 布居误差为目标（{POPULATION_TARGET}）的 {ratio:.2} 倍{capped}", times[k]))
        }
        None => unread.first().map(|&k| format!("{} 个时刻（最早 t = {} µs）的布居误差读不出（见提示）", unread.len(), times[k])),
    };
    let motion = short.first().map(|&k| format!("{} 个时刻（最早 t = {} µs）的温度、平均速度或推力超出目标或误差读不出（见计算详情）", short.len(), times[k]));
    rows.into_iter().chain(motion).collect::<Vec<_>>().join("；")
}

/// A stage of the solve's pipeline (`motion_solve::Stage`, `18_solve.md` §6) in the contract's shape: `step` --
/// "model", "scout", "pilot", "product" -- and `stepUs` the rung τ the scout, the pilot or the product runs
/// at. Read by `readStage` in src/solver-client.ts for the app's course of a running solve (src/solve-progress.ts)
/// alone: no part of the result, kept nowhere.
fn stage(stage: &Stage) -> Value {
    let (step, tau) = match *stage {
        Stage::Model => ("model", None),
        Stage::Scout { tau, .. } => ("scout", Some(tau)),
        Stage::Pilot { tau, .. } => ("pilot", Some(tau)),
        Stage::Product { tau, .. } => ("product", Some(tau)),
    };
    let mut out = json!({"step": step});
    if let Some(tau) = tau {
        out["stepUs"] = json!(tau);
    }
    out
}

/// A motion request -- its whole native line mapped and checked by `motion_atom::Request::from_native` (a trajectory
/// alone of the complete 32-state model on a finite grid) -- through the solver: every checkpoint published as it is made,
/// every stage of its pipeline handed to `staged` as it comes (`stage`), the final solution returned.
pub fn solve(model: &Model, line: &Value, options: &Options, publish: &mut dyn FnMut(&Value), staged: &mut dyn FnMut(&Value)) -> Result<Value, String> {
    let started = Instant::now();
    let request = Request::from_native(line)?;
    solve_request(model, &request, options.device == Device::Gpu, started, publish, staged)
}

/// The solve of a mapped request in the protocol (`solve`): the checkpoints published, the stages handed on, the final
/// result returned.
fn solve_request(model: &Model, request: &Request, gpu: bool, started: Instant, publish: &mut dyn FnMut(&Value), staged: &mut dyn FnMut(&Value)) -> Result<Value, String> {
    let (_, groups) = lattice_core_adapter::groups(model)?;
    let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
    // A checkpoint that does not make a result (a defect) is that checkpoint lost alone: the final result is delivered by
    // itself, whatever the checkpoints did, and says so in its ledger's hints (`lost_checkpoints`).
    let mut lost: (usize, Option<String>) = (0, None);
    let mut observe = |message: Message| match message {
        Message::Checkpoint(checkpoint, remaining) => match result(request, &initial, &checkpoint, &groups, Some(remaining), gpu, started) {
            Ok(value) => publish(&value),
            Err(e) => {
                lost.0 += 1;
                lost.1.get_or_insert(e);
            }
        },
        Message::Stage(s) => staged(&stage(&s)),
    };
    let solution = engine::solve(request, &mut observe)?;
    // The run record, once per solve, to the lane's log (stderr; `20_ownership.md` §3).
    eprintln!("motion run record: {:?}", solution.record);
    let mut value = result(request, &initial, &solution, &groups, None, gpu, started)?;
    lost_checkpoints(&mut value, lost);
    Ok(value)
}

/// The final result's hint that `lost.0` checkpoints made no result, with the first reason (`lost.1`), among the
/// ledger's hints (reader: the app's details and status line, as every hint, src/app.ts); nothing where none was lost.
fn lost_checkpoints(value: &mut Value, lost: (usize, Option<String>)) {
    let (count, Some(reason)) = lost else { return };
    let hint = format!("{count} 个中间结果没有生成（首个原因：{reason}），计算中途的显示因此少了这些更新；最终结果不受影响");
    let approximations = &mut value["diagnostics"]["approximations"];
    match approximations["hints"].as_array_mut() {
        Some(hints) => hints.push(json!(hint)),
        None => approximations["hints"] = json!([hint]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lost checkpoints are one hint of the final result, after the ledger's own, with their count and first reason;
    /// none lost, no hint.
    #[test]
    fn lost_checkpoints_are_a_hint_of_the_final_result() {
        let mut none = json!({"diagnostics": {"approximations": {"totals": {}}}});
        lost_checkpoints(&mut none, (0, None));
        assert!(none["diagnostics"]["approximations"].get("hints").is_none());
        let mut first = none.clone();
        lost_checkpoints(&mut first, (2, Some("原因".into())));
        let hints = first["diagnostics"]["approximations"]["hints"].as_array().unwrap();
        assert!(hints.len() == 1 && hints[0].as_str().unwrap().starts_with("2 个中间结果没有生成（首个原因：原因）"), "{hints:?}");
        let mut after = json!({"diagnostics": {"approximations": {"hints": ["账的提示"]}}});
        lost_checkpoints(&mut after, (1, Some("原因".into())));
        assert_eq!(after["diagnostics"]["approximations"]["hints"].as_array().unwrap().len(), 2);
        assert_eq!(after["diagnostics"]["approximations"]["hints"][0], json!("账的提示"));
    }

    /// The rows P are projected onto {P ≥ 0, ΣP = 1 − L}: a round-off below zero lifted, the mass the held share; at
    /// mass 1 the population core's simplex bit for bit; every atom lost, every P 0.
    #[test]
    fn the_rows_are_projected_onto_the_held_share() {
        let row = [0.5, 0.31, -1e-9, 0.0];
        let p = pipeline::simplex_of(&row, 0.8);
        assert!((p.iter().sum::<f64>() - 0.8).abs() < 1e-15 && p.iter().all(|&x| x >= 0.0), "{p:?}");
        assert_eq!(pipeline::simplex_of(&row, 1.0), pipeline::simplex(&row));
        assert_eq!(pipeline::simplex_of(&[1e-17, 0.0], 0.0), vec![0.0, 0.0]);
    }

    /// The protocol end to end on the testing scene two-level-rest (2 µs, 3 outputs): the stages in order with their
    /// steps, the checkpoints marked, the final result in the one contract -- the rows P with the loss summing to one,
    /// row 0 the initial diagonal, the sample errors' largest the estimated maximum, the state the engine's
    /// verdict, the ledger's four totals, the motion block's keys.
    #[test]
    fn a_testing_scene_goes_through_the_protocol() {
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let model: Model = serde_json::from_value(json!({"dimension": 32, "states": request.states, "hReal": [], "hImag": [], "collapse": []})).unwrap();
        let (mut checkpoints, mut stages) = (Vec::new(), Vec::new());
        let out = solve_request(&model, &request, true, Instant::now(), &mut |v| checkpoints.push(v.clone()), &mut |v| stages.push(v.clone())).unwrap();
        let steps: Vec<&str> = stages.iter().map(|s| s["step"].as_str().unwrap()).collect();
        assert_eq!(steps.first(), Some(&"model"));
        assert_eq!(steps.last(), Some(&"product"));
        assert!(stages.iter().filter(|s| ["scout", "pilot", "product"].contains(&s["step"].as_str().unwrap())).all(|s| s["stepUs"].as_f64().unwrap() > 0.0));
        assert!(checkpoints.iter().all(|c| c["progress"] == json!(true)));
        assert!(out["progress"].is_null());
        let rows: Vec<Vec<f64>> = out["populations"].as_array().unwrap().iter().map(|r| r.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
        assert_eq!(rows.len(), 3);
        let loss: Vec<f64> = out["motion"]["lossProbability"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert!(rows.iter().zip(&loss).all(|(r, l)| (r.iter().sum::<f64>() + l - 1.0).abs() <= 5e-6 && r.iter().all(|p| (0.0..=1.0).contains(p))));
        assert!(out["diagnostics"]["initialStateError"].as_f64().unwrap() <= 1e-10);
        let accuracy = &out["populationAccuracy"];
        let errors: Vec<f64> = accuracy["sampleErrors"].as_array().unwrap().iter().filter_map(|x| x.as_f64()).collect();
        assert_eq!(accuracy["estimatedMaximumError"].as_f64().unwrap(), errors.iter().fold(0.0_f64, |a, &b| a.max(b)));
        assert_eq!(accuracy["requestedTolerance"], json!(POPULATION_TARGET));
        assert_eq!(accuracy["status"] == json!("estimated-partial"), accuracy["beyond"].is_array() || accuracy["unread"].is_array());
        let totals = &out["diagnostics"]["approximations"]["totals"];
        assert!(totals["population"]["error"].is_number() && totals["population"]["target"].is_number(), "{totals}");
        for key in ["temperature", "velocity", "push"] {
            assert!(totals[key].is_null() || totals[key]["error"].is_number() && totals[key]["target"].is_number(), "{key}: {totals}");
        }
        assert_eq!(out["diagnostics"]["deviceNote"], json!(GPU_ABSENT));
        let motion = out["motion"].as_object().unwrap();
        for key in ["temperatureUK", "temperatureTotalUK", "lossProbability", "classical", "momentum", "position", "trajectories", "timeStepUs", "trapFrequencyKHz"] {
            assert!(motion.contains_key(key), "{key}");
        }
        assert!(motion["trajectories"].as_u64().unwrap() > 0);
    }

    /// A sample whose error the solve could not read (B3) is delivered unread -- its error null, listed in `unread`, the
    /// state partial with a reason -- and the rest as they are; never a refusal of the whole result.
    #[test]
    fn an_unread_sample_is_delivered_unread() {
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let model: Model = serde_json::from_value(json!({"dimension": 32, "states": request.states, "hReal": [], "hImag": [], "collapse": []})).unwrap();
        let (_, groups) = lattice_core_adapter::groups(&model).unwrap();
        let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
        let mut solution = engine::solve(&request, &mut |_| {}).unwrap();
        solution.estimated_errors[1] = None;
        let out = result(&request, &initial, &solution, &groups, None, false, Instant::now()).unwrap();
        let accuracy = &out["populationAccuracy"];
        assert!(accuracy["sampleErrors"][1].is_null() && accuracy["sampleErrors"][2].is_number());
        assert_eq!(accuracy["unread"], json!([1]));
        assert_eq!(accuracy["status"], json!("estimated-partial"));
        assert!(accuracy["reason"].as_str().unwrap().contains("读不出"));
    }

    /// The state is the whole run's (FINAL §2.5, §2.8): every population sample within, but a look of the total T, the
    /// mean velocity or the push unread (or beyond) -- the result partial, its reason naming those outputs, the
    /// population lists empty.
    #[test]
    fn an_unread_motion_look_makes_the_result_partial() {
        use motion_stats::{Look, Quantity};
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let model: Model = serde_json::from_value(json!({"dimension": 32, "states": request.states, "hReal": [], "hImag": [], "collapse": []})).unwrap();
        let (_, groups) = lattice_core_adapter::groups(&model).unwrap();
        let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
        let mut solution = engine::solve(&request, &mut |_| {}).unwrap();
        let within = result(&request, &initial, &solution, &groups, None, false, Instant::now()).unwrap();
        assert_eq!(within["populationAccuracy"]["status"], json!("estimated-converged"), "{}", within["populationAccuracy"]);
        let mut looks: Vec<Look> = solution.approximations.looks().to_vec();
        let k = looks.iter().position(|l| l.quantity == Quantity::Temperature && l.output == 2).expect("a total T look at output 2");
        looks[k].account.step = f64::NAN;
        solution.approximations = Ledger::new(looks);
        let out = result(&request, &initial, &solution, &groups, None, false, Instant::now()).unwrap();
        let accuracy = &out["populationAccuracy"];
        assert_eq!(accuracy["status"], json!("estimated-partial"));
        assert!(accuracy.get("beyond").is_none() && accuracy.get("unread").is_none(), "{accuracy}");
        assert!(accuracy["reason"].as_str().unwrap().contains("1 个时刻（最早 t = 2 µs）的温度、平均速度或推力"), "{accuracy}");
    }

    /// A held atoms' quantity with no estimate (fewer than two atoms held) is null in the result with its error --
    /// never zero, never the value before: T, the velocity, n̄ -- and a kind without a total has a null total; the rest
    /// is delivered, the rows P (always read) among it.
    #[test]
    fn a_value_without_an_estimate_is_null() {
        let mut request = motion_atom::testing::scene("two-level-rest");
        request.times_us = vec![0.0, 1.0, 2.0];
        let model: Model = serde_json::from_value(json!({"dimension": 32, "states": request.states, "hReal": [], "hImag": [], "collapse": []})).unwrap();
        let (_, groups) = lattice_core_adapter::groups(&model).unwrap();
        let initial: Vec<f64> = (0..STATES).map(|i| request.initial_density[(i, i)].re).collect();
        let mut solution = engine::solve(&request, &mut |_| {}).unwrap();
        solution.temperature_uk[2] = [None; 3];
        solution.temperature_errors_uk[2] = [None; 3];
        solution.temperature_total_uk[2] = None;
        solution.temperature_total_errors_uk[2] = None;
        solution.mean_velocity_mps[2] = [None; 3];
        solution.mean_occupation[2] = [None; 3];
        solution.totals.temperature = None;
        let out = result(&request, &initial, &solution, &groups, None, false, Instant::now()).unwrap();
        assert!(out["populations"][2].is_array() && out["populations"][1].is_array());
        let motion = &out["motion"];
        for key in ["temperatureUK", "meanVelocityMps", "meanOccupation", "temperatureErrorUK"] {
            assert!(AXES.iter().all(|a| motion[key][a][2].is_null()), "{key}: {}", motion[key]);
        }
        for key in ["temperatureUK", "meanVelocityMps", "meanOccupation"] {
            assert!(AXES.iter().all(|a| motion[key][a][1].is_number()), "{key}: {}", motion[key]);
        }
        assert!(motion["temperatureTotalUK"][2].is_null() && motion["temperatureTotalUK"][1].is_number());
        assert!(motion["temperatureTotalErrorUK"][2].is_null());
        assert!(out["diagnostics"]["approximations"]["totals"]["temperature"].is_null());
        assert!(out["diagnostics"]["approximations"]["totals"]["population"]["error"].is_number());
    }
}
