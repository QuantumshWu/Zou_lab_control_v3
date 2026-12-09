//! Atom Workbench native worker: JSONL requests on stdin, one response line
//! per request on stdout. Every rb87-full/2 solve is served by the one solver
//! (`motion_solve`) through `adapter`: an atom that moves in 3D, or one held
//! at the focus -- the motion's special case. Matrices in the public
//! protocol are row-major, frequencies are rad/us, collapse amplitudes are
//! sqrt(1/us).
//!
//! # Defects
//! A panic anywhere in a request's solve -- on this thread or on a thread of a
//! solver's pool, whose join hands it on to the caller -- is a defect of the
//! engine, never a result: the request is answered with an error that names
//! where it was raised and its message (`answered`), and the worker serves the
//! next request. The panic hook records the place and the message on the thread
//! that raises it, before the unwinding reaches the request (`DEFECT`); nothing
//! of a solve is changed by it.
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::panic::{self, AssertUnwindSafe};
use std::sync::{Mutex, Once};

mod adapter;
const NATIVE_PROTOCOL: &str = "atom-lindblad-jsonl/3";
const FULL_MODEL_SCHEMA: &str = "rb87-full/2";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Request {
    #[serde(default)]
    id: Value,
    #[serde(default)]
    op: Option<String>,
    /// The model: read by the solver's own mapping of the whole line (`adapter::solve`); here its presence alone.
    #[serde(default)]
    model: Option<Value>,
    #[serde(default)]
    model_schema: Option<String>,
    #[serde(default)]
    progress: bool,
    /// A batch's points (`op` "batch"): each a solve's `options` and `model`, read by `adapter::solve_batch`.
    #[serde(default)]
    points: Option<Vec<Value>>,
}

/// The first panic since a request began, as the panic hook recorded it: where it was raised and its message (# Defects).
static DEFECT: Mutex<Option<String>> = Mutex::new(None);

/// A panic's message: its payload's text, a `&str` or a `String` (`panic!`'s two).
fn payload_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| payload.downcast_ref::<String>().cloned()).unwrap_or_else(|| "（无文字信息）".into())
}

/// The work of a request answered whatever it does (# Defects): its value, or where a panic unwound out of it, the
/// request `id`'s error with the panic's place and message. The hook that records them keeps the default one's report
/// on stderr; it is installed once, for every thread.
fn answered(id: &Value, work: impl FnOnce() -> Value) -> Value {
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let default = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            let place = info.location().map_or_else(|| "位置不明".into(), |at| format!("{}:{}:{}", at.file(), at.line(), at.column()));
            let mut defect = DEFECT.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            defect.get_or_insert_with(|| format!("{place}：{}", payload_text(info.payload())));
            drop(defect);
            default(info);
        }));
    });
    DEFECT.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
    match panic::catch_unwind(AssertUnwindSafe(work)) {
        Ok(value) => value,
        Err(payload) => {
            let defect = DEFECT.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take().unwrap_or_else(|| payload_text(&*payload));
            json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":format!("求解中断：引擎内部出错（{defect}）。这是引擎缺陷，请把请求文件发给开发者。")})
        }
    }
}

fn write_line(message: &Value) -> bool {
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut out, message).is_ok() && writeln!(out).is_ok() && out.flush().is_ok()
}

/// One protocol response to a request and its line. `capabilities` and `warmup` (the
/// worker start-up numerical self-check, `warmup`) are operations, and so is `batch`: the rb87-full/2 solves of its
/// `points` as one batch (`adapter::solve_batch`), each point answered as soon as it has ended by a `point` progress
/// line -- its place `point` in the batch with its `result` or its `error`, in whatever order the points end --,
/// with `progress` each point's stages as `stage` progress with its `point`, and the batch by `{points: n}` when
/// every point has ended; and `trap`: the tweezer's trap of the line's model, before any solve (adapter.rs `trap`).
/// Anything else is an rb87-full/2 solve,
/// which with `progress` first streams every checkpoint's result as `checkpoint`
/// progress (the same contract, marked `progress`), and a motion solve's stages as
/// `stage` progress (adapter.rs `stage`).
fn respond(request: Request, line: &Value) -> Value {
    let id = request.id;
    let stamp = |mut result: Value| {
        result["protocol"] = json!(NATIVE_PROTOCOL);
        result["modelSchema"] = json!(FULL_MODEL_SCHEMA);
        result
    };
    match request.op.as_deref() {
        Some("capabilities") => return json!({"id":id,"protocol":NATIVE_PROTOCOL,"capabilities":[FULL_MODEL_SCHEMA]}),
        Some("warmup") => {
            return match warmup() {
                Ok(()) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"ready":true}),
                Err(error) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":error}),
            }
        }
        Some("batch") => {
            let points = match (request.model_schema.as_deref(), request.points) {
                (Some(FULL_MODEL_SCHEMA), Some(points)) => points,
                (Some(FULL_MODEL_SCHEMA), None) => return json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":"A batch requires its points"}),
                _ => return json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":format!("Unsupported native model schema; this worker serves {FULL_MODEL_SCHEMA}")}),
            };
            let mut ended = |point: usize, result: Result<Value, String>| {
                let mut line = json!({"id":id,"protocol":NATIVE_PROTOCOL,"progress":"point","point":point});
                match result {
                    Ok(result) => line["result"] = stamp(result),
                    Err(error) => line["error"] = json!(error),
                }
                write_line(&line);
            };
            let mut staged = |point: usize, stage: &Value| {
                if request.progress {
                    write_line(&json!({"id":id,"protocol":NATIVE_PROTOCOL,"progress":"stage","point":point,"stage":stage}));
                }
            };
            let mut published = |point: usize, result: &Value| {
                if request.progress {
                    write_line(&json!({"id":id,"protocol":NATIVE_PROTOCOL,"progress":"checkpoint","point":point,"result":stamp(result.clone())}));
                }
            };
            adapter::solve_batch(&points, &mut ended, &mut staged, &mut published);
            return json!({"id":id,"protocol":NATIVE_PROTOCOL,"result":{"points":points.len()}});
        }
        // The tweezer's trap of the line's model, before any solve (adapter.rs `trap`): no stage, no checkpoint.
        Some("trap") => {
            let result = match (request.model_schema.as_deref(), request.model.as_ref()) {
                (Some(FULL_MODEL_SCHEMA), Some(_)) => adapter::trap(line),
                (Some(FULL_MODEL_SCHEMA), None) => Err("The trap requires a model".into()),
                _ => Err(format!("Unsupported native model schema; this worker serves {FULL_MODEL_SCHEMA}")),
            };
            return match result {
                Ok(result) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"result":result}),
                Err(error) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":error}),
            };
        }
        Some(_) => return json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":"Unknown native operation"}),
        None => {}
    }
    let mut publish = |checkpoint: &Value| {
        if request.progress {
            write_line(&json!({"id":id,"protocol":NATIVE_PROTOCOL,"progress":"checkpoint","result":stamp(checkpoint.clone())}));
        }
    };
    // A solve's stages (adapter.rs `stage`), with `progress` only, as `stage` progress: no result.
    let mut staged = |stage: &Value| {
        if request.progress {
            write_line(&json!({"id":id,"protocol":NATIVE_PROTOCOL,"progress":"stage","stage":stage}));
        }
    };
    let result = match (request.model_schema.as_deref(), request.model.as_ref()) {
        (Some(FULL_MODEL_SCHEMA), Some(_)) => adapter::solve(line, &mut publish, &mut staged),
        (Some(FULL_MODEL_SCHEMA), None) => Err("A solve request requires a model".into()),
        _ => Err(format!("Unsupported native model schema; this worker serves {FULL_MODEL_SCHEMA}")),
    };
    match result {
        Ok(result) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"result":stamp(result)}),
        Err(error) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":error}),
    }
}

/// The worker's start-up self-check: the engine's own eigen-decomposition on a small matrix whose answer is known
/// (a 2 × 2 rotation generator: eigenvalues ±i), so a worker whose numerics do not run says so before any solve.
fn warmup() -> Result<(), String> {
    use motion_core::{eig, Mat, C64};
    let a = Mat { rows: 2, cols: 2, data: vec![C64::ZERO, C64::ONE, -C64::ONE, C64::ZERO] };
    let (e, _) = eig(&a).map_err(|e| format!("自检的本征分解没有收敛（{} 次迭代）", e.iterations))?;
    let mut values: Vec<f64> = e.values.iter().map(|z| z.im).collect();
    values.sort_by(f64::total_cmp);
    if e.values.iter().all(|z| z.re.abs() <= 1e-12) && (values[0] + 1.0).abs() <= 1e-12 && (values[1] - 1.0).abs() <= 1e-12 {
        Ok(())
    } else {
        Err(format!("自检的本征值不对：{:?}", e.values))
    }
}

/// The sources this solver was compiled from, with their hashes: the release packaging compares them with the
/// source tree (`scripts/numeric-source-manifest.mjs`). Written by `desktop-native/solver/build.rs`.
#[cfg(feature = "embedded")]
pub fn embedded_source_manifest() -> &'static str {
    include_str!(env!("ATOM_NUMERIC_MANIFEST"))
}

/// Shared JSONL entry used by the ordinary solver executable and the native
/// desktop executable's isolated --worker process. Numerical code is shared.
pub fn main() {
    for line in io::stdin().lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(e) => {
                eprintln!("stdin: {e}");
                break;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        let output = match serde_json::from_str::<Value>(&line).and_then(|value| Request::deserialize(&value).map(|request| (request, value))) {
            Ok((request, value)) => answered(&request.id.clone(), || respond(request, &value)),
            Err(error) => json!({"id":null,"protocol":NATIVE_PROTOCOL,"error":format!("Invalid request: {error}")}),
        };
        if !write_line(&output) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request(line: Value) -> Value {
        respond(Request::deserialize(&line).unwrap(), &line)
    }
    /// A defect is an error, at once, and the worker serves on (# Defects): a request whose work panics on a thread of a
    /// pool -- the solver's pool's way, a join handing the panic on -- is answered within seconds with the error that
    /// names the panic's place (this file) and its message and says it is the engine's defect; the next request is
    /// answered as ever.
    #[test]
    fn a_panic_in_a_solve_is_an_error_and_the_worker_serves_on() {
        use rayon::prelude::*;
        let started = std::time::Instant::now();
        let out = answered(&json!(11), || {
            (0..64_u32).into_par_iter().for_each(|i| assert!(i != 37, "a defect at {i}"));
            json!({"id":11})
        });
        let error = out["error"].as_str().unwrap_or("").to_owned();
        eprintln!("{:?}: {error}", started.elapsed());
        assert!(out["id"] == json!(11) && error.contains("main.rs") && error.contains("a defect at 37") && error.contains("这是引擎缺陷"), "{out}");
        assert!(started.elapsed() < std::time::Duration::from_secs(5));
        assert_eq!(request(json!({"id":12,"op":"capabilities"}))["capabilities"], json!([FULL_MODEL_SCHEMA]));
        assert_eq!(answered(&json!(13), || json!({"id":13,"result":1})), json!({"id":13,"result":1}));
    }
    #[test]
    fn operations_report_the_single_schema_and_a_numerical_self_check() {
        assert_eq!(request(json!({"id":0,"op":"capabilities"}))["capabilities"], json!([FULL_MODEL_SCHEMA]));
        let warm = request(json!({"id":-1,"op":"warmup"}));
        assert_eq!(warm["ready"], true, "{warm}");
        assert!(request(json!({"id":1,"op":"unknown"}))["error"].is_string());
    }
    #[test]
    fn solves_require_the_full_model_schema() {
        let model = json!({"dimension":1,"states":["a"]});
        for schema in [Value::Null, json!("generic-lindblad/1")] {
            let out = request(json!({"id":2,"modelSchema":schema,"model":model,"options":{"meanOnly":true}}));
            assert!(out["error"].as_str().unwrap().contains("Unsupported native model schema"), "{out}");
        }
        let out = request(json!({"id":3,"modelSchema":FULL_MODEL_SCHEMA,"model":model}));
        assert!(out["error"].is_string(), "{out}");
        let out = request(json!({"id":4,"modelSchema":FULL_MODEL_SCHEMA}));
        assert!(out["error"].as_str().unwrap().contains("requires a model"), "{out}");
    }
    /// The grid a trajectory names is finite: 2 to 2000 samples over a positive duration of at most 10 s, whether the
    /// atom moves or is held.
    #[test]
    fn a_request_names_a_finite_grid() {
        let solve = |change: &dyn Fn(&mut Value)| {
            let mut line = scene("R1_TWEEZER", 10., 5);
            change(&mut line);
            request(line)["error"].as_str().unwrap_or("").to_owned()
        };
        for samples in [1, 2001] {
            assert!(solve(&|l| l["options"]["samples"] = json!(samples)).contains("A trajectory has 2 to 2000 samples"), "{samples}");
        }
        assert!(solve(&|l| l["options"]["durationUs"] = json!(0)).contains("positive"));
        assert!(solve(&|l| l["options"]["durationUs"] = json!(1.5e7)).contains("10 s"));
    }
    /// A reference scene's native line as the app builds it (motion-solve/refs/scenes): R1_TWEEZER, the default tweezer alone;
    /// R9_PUSH, a sigma+ beam whose radiation pressure pushes every atom out of the trap. Shortened to `duration` us and
    /// `samples` outputs.
    fn scene(name: &str, duration: f64, samples: usize) -> Value {
        let text = match name {
            "R1_TWEEZER" => include_str!("../motion-solve/refs/scenes/R1_TWEEZER.json"),
            _ => include_str!("../motion-solve/refs/scenes/R9_PUSH.json"),
        };
        let mut line: Value = serde_json::from_str(text).unwrap();
        line["options"]["durationUs"] = json!(duration);
        line["options"]["samples"] = json!(samples);
        line
    }
    /// `trap` answers the tweezer's trap of a line at once, before any solve: R1_TWEEZER's frequencies are those of the
    /// reference that scene's expectation derives for its reported trap -- the tweezer alone, no other light
    /// (motion-solve/refs/expect/R1_TWEEZER.json) --, the same for the atom held (no motion block's axis and
    /// temperature).
    #[test]
    fn the_trap_operation_answers_the_tweezer_s_frequencies() {
        let frequencies = |line: &Value| {
            let out = request(line.clone());
            assert!(out["error"].is_null(), "{out}");
            let f = &out["result"]["trapFrequencyKHz"];
            [f["x"].as_f64().unwrap(), f["y"].as_f64().unwrap(), f["z"].as_f64().unwrap()]
        };
        let mut line = scene("R1_TWEEZER", 10., 5);
        line["op"] = json!("trap");
        let moving = frequencies(&line);
        for (got, expected) in moving.iter().zip([11.929110228767618, 74.64738070817195, 74.64738070817195]) {
            assert!((got - expected).abs() <= 1e-6 * expected, "{moving:?}");
        }
        let mut held = line.clone();
        for key in ["axis", "temperatureUK"] {
            held["model"]["motion"].as_object_mut().unwrap().remove(key);
        }
        assert_eq!(frequencies(&held), moving);
    }
    /// A motion request is a trajectory alone of 3D motion, its trap one of its beams, read by the solver's own mapping
    /// (motion_atom::Request::from_native), computed on the CPU (a request names no device).
    #[test]
    fn a_motion_request_is_3d_motion_in_the_trap_it_names() {
        let error = |line: Value| request(line)["error"].as_str().unwrap_or("").to_owned();
        let mut mean = scene("R1_TWEEZER", 10., 5);
        mean["options"]["includeMean"] = json!(true);
        assert!(error(mean).contains("a trajectory alone"));
        let mut along = scene("R1_TWEEZER", 10., 5);
        along["model"]["motion"]["axis"] = json!("z");
        let refused = error(along);
        assert!(refused.contains("三维"), "{refused}");
        let mut unnamed = scene("R1_TWEEZER", 10., 5);
        unnamed["model"]["motion"]["trapBeamId"] = json!("lattice");
        assert!(error(unnamed).contains("trapBeamId lattice names none of its beams"));
    }
    /// A motion result in the one contract (contract §2.2), checkpoints first: the rows before the projection sum to one
    /// (the adapter's trace gate), every published population lies in [0, 1], the sample errors' largest is the estimated
    /// maximum, no device named (a request from before 2026-12-04 that names one is solved on the CPU as any other),
    /// and no checkpoint mark on the final result.
    #[test]
    fn a_motion_result_keeps_the_contract() {
        let mut line = scene("R1_TWEEZER", 20., 21);
        line["id"] = json!(8);
        line["progress"] = json!(true);
        line["options"]["device"] = json!("gpu");
        let out = request(line);
        assert!(out["error"].is_null(), "{}", out["error"]);
        let result = &out["result"];
        assert!(result["progress"].is_null() && result["diagnostics"]["estimatedRemainingMs"].is_null());
        assert!(result["diagnostics"]["traceError"].as_f64().unwrap() <= 1e-7);
        let rows: Vec<Vec<f64>> = result["populations"].as_array().unwrap().iter().map(|row| row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect();
        assert!(rows.iter().flatten().all(|p| (0. ..=1.).contains(p)));
        assert!(rows.iter().all(|row| (row.iter().sum::<f64>() - 1.).abs() <= 5e-6));
        let accuracy = &result["populationAccuracy"];
        let errors: Vec<f64> = accuracy["sampleErrors"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!(accuracy["estimatedMaximumError"].as_f64().unwrap(), errors.iter().fold(0., |a: f64, &b| a.max(b)));
        assert_eq!(accuracy["requestedTolerance"], json!(motion_core::units::POPULATION_TARGET));
        // The state is the engine's verdict, with the samples it puts beyond (each one's estimate above the target) and
        // why; none where it is converged, whatever the largest estimate reads.
        let beyond: Vec<usize> = accuracy["beyond"].as_array().map_or(vec![], |b| b.iter().map(|x| x.as_u64().unwrap() as usize).collect());
        assert_eq!(accuracy["status"] == json!("estimated-partial"), !beyond.is_empty(), "{accuracy}");
        assert_eq!(accuracy["reason"].is_string(), !beyond.is_empty(), "{accuracy}");
        assert!(beyond.iter().all(|&k| errors[k] > motion_core::units::POPULATION_TARGET), "{accuracy}");
        assert!(result["diagnostics"].get("device").is_none() && result["diagnostics"].get("deviceNote").is_none(), "{}", result["diagnostics"]);
        let ledger = &result["diagnostics"]["approximations"];
        assert!(ledger["totals"]["population"]["target"].is_number() && ledger["items"].is_array());
    }
    /// Every atom lost (R9_PUSH: radiation pressure far beyond the trap's force pushes the atoms out within the scene's own 200 us): the loss
    /// one from the output every atom has left by and never decreasing, the rows P (held and in a state) 0 there, T and
    /// n̄ null -- no estimate, never zero or the value before --, outside the validated regime, and the
    /// hint from when.
    #[test]
    fn a_motion_whose_every_atom_is_lost_reports_the_loss() {
        let mut line = scene("R9_PUSH", 200., 41);
        line["id"] = json!(10);
        let out = request(line);
        assert!(out["error"].is_null(), "{}", out["error"]);
        let result = &out["result"];
        let loss: Vec<f64> = result["motion"]["lossProbability"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect();
        assert_eq!(loss[0], 0.);
        assert!(loss.windows(2).all(|w| w[1] >= w[0]), "{loss:?}");
        let gone = loss.iter().position(|&l| l == 1.).unwrap_or_else(|| panic!("every atom leaves within the run: {loss:?}"));
        let rows = result["populations"].as_array().unwrap();
        assert!(rows[gone..].iter().all(|r| r.as_array().is_some_and(|r| r.iter().all(|x| x.as_f64() == Some(0.)))), "no atom held: every P is 0");
        assert!(rows[0].is_array());
        let classical = result["motion"]["classical"].as_array().unwrap();
        assert!(classical[gone..].iter().all(|c| c == false), "{classical:?}");
        let motion = &result["motion"];
        assert!(motion["temperatureTotalUK"].as_array().unwrap()[gone..].iter().all(Value::is_null), "{}", motion["temperatureTotalUK"]);
        for key in ["temperatureUK", "meanOccupation"] {
            assert!(["x", "y", "z"].iter().all(|a| motion[key][a].as_array().unwrap()[gone..].iter().all(Value::is_null)), "{key}: {}", motion[key]);
        }
        // No atom held is no output beyond its target: a hint, apart from the flag (the ledger's `hints`).
        let hints = &result["diagnostics"]["approximations"]["hints"];
        assert!(hints.as_array().is_some_and(|h| h.iter().any(|x| x.as_str().is_some_and(|s| s.contains("原子全部丢失")))), "{hints}");
    }
    /// A result carries its end's errors: one a state -- none above the end sample's error, the largest of them grown
    /// by the projection's metric -- and the loss's, which an atom held at the focus has none of.
    #[test]
    fn a_result_carries_the_error_of_each_state_at_its_end() {
        let mut line = scene("R1_TWEEZER", 10., 5);
        let motion = line["model"]["motion"].as_object_mut().unwrap();
        motion.remove("axis");
        motion.remove("temperatureUK");
        let out = request(line);
        let accuracy = &out["result"]["populationAccuracy"];
        let (end, total) = (&accuracy["endErrors"], accuracy["sampleErrors"][4].as_f64().unwrap());
        let states = end["states"].as_array().unwrap();
        assert_eq!(states.len(), 32);
        assert!(states.iter().all(|e| e.as_f64().is_some_and(|e| (0.0..=total + 1e-15).contains(&e))), "{end} against {total}");
        assert!(end["loss"].is_null(), "{end}");
        // An F manifold's sum has its own error, no larger than its states' added.
        let groups = end["groups"].as_object().unwrap();
        assert_eq!(groups.len(), 9);
        let labels: Vec<String> = out["result"]["states"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
        for (name, members) in motion_solve::row_groups(&labels) {
            let (own, added) = (groups[&name].as_f64().unwrap(), members.iter().map(|&s| states[s].as_f64().unwrap()).sum::<f64>());
            assert!(own >= 0.0 && own <= added + 1e-15, "{name}: {own} against {added}");
        }
    }
    /// A batch answers each of its points as that point ends -- the result of the point's own solve, or its refusal
    /// while the others run --, then itself with how many points it had.
    #[test]
    fn a_batch_answers_each_point_as_its_own_solve() {
        let held = |duration: f64| {
            let mut line = scene("R1_TWEEZER", duration, 5);
            let motion = line["model"]["motion"].as_object_mut().unwrap();
            motion.remove("axis");
            motion.remove("temperatureUK");
            line
        };
        let mut bad = held(10.);
        bad["options"]["samples"] = json!(1);
        let lines = [held(10.), bad, held(20.)];
        let mut ended: Vec<(usize, Result<Value, String>)> = Vec::new();
        adapter::solve_batch(&lines, &mut |point, result| ended.push((point, result)), &mut |_, _| {}, &mut |_, _| {});
        ended.sort_by_key(|e| e.0);
        assert_eq!(ended.iter().map(|e| e.0).collect::<Vec<_>>(), [0, 1, 2]);
        assert!(ended[1].1.as_ref().is_err_and(|e| e.contains("A trajectory has 2 to 2000 samples")), "{:?}", ended[1].1);
        for k in [0, 2] {
            let alone = request(lines[k].clone());
            let point = ended[k].1.as_ref().unwrap();
            for key in ["timesUs", "populations", "populationAccuracy"] {
                assert_eq!(point[key], alone["result"][key], "point {k}: {key}");
            }
        }
        let out = request(json!({"id":21,"op":"batch","modelSchema":FULL_MODEL_SCHEMA,"points":[]}));
        assert_eq!(out["result"], json!({"points":0}), "{out}");
        assert!(request(json!({"id":22,"op":"batch","modelSchema":FULL_MODEL_SCHEMA}))["error"].as_str().unwrap().contains("requires its points"));
    }
    /// The same scene without the motion's axis and temperature is the atom held at the focus: solved by the same
    /// solver, the one contract without a motion block, the rows summing to one; with the long-time means asked,
    /// one entry per standard T; the axis without the temperature is neither and is refused.
    #[test]
    fn a_request_without_motion_is_the_atom_held_at_the_focus() {
        let held = |options: &dyn Fn(&mut Value)| {
            let mut line = scene("R1_TWEEZER", 10., 5);
            let motion = line["model"]["motion"].as_object_mut().unwrap();
            motion.remove("axis");
            motion.remove("temperatureUK");
            options(&mut line);
            request(line)
        };
        let out = held(&|_| {});
        assert!(out["error"].is_null(), "{}", out["error"]);
        let result = &out["result"];
        assert!(result.get("motion").is_none() && result.get("meanHorizons").is_none(), "{result}");
        let rows = result["populations"].as_array().unwrap();
        assert_eq!(rows.len(), 5);
        assert!(rows.iter().all(|row| (row.as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).sum::<f64>() - 1.).abs() <= 5e-6));
        assert_eq!(result["populationAccuracy"]["requestedTolerance"], json!(motion_core::units::POPULATION_TARGET));
        assert_eq!(result["populationAccuracy"]["status"], json!("estimated-converged"), "{}", result["populationAccuracy"]);
        let out = held(&|line| line["options"]["includeMean"] = json!(true));
        assert!(out["error"].is_null(), "{}", out["error"]);
        assert_eq!(out["result"]["meanHorizons"].as_array().unwrap().len(), 2);
        assert_eq!(out["result"]["populations"].as_array().unwrap().len(), 5);
        let mut half = scene("R1_TWEEZER", 10., 5);
        half["model"]["motion"].as_object_mut().unwrap().remove("temperatureUK");
        assert!(request(half)["error"].as_str().unwrap().contains("together"));
    }
}
