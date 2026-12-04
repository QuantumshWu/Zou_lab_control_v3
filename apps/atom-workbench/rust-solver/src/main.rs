//! Atom Workbench native worker: JSONL requests on stdin, one response line
//! per request on stdout. Every rb87-full/2 solve is served by the population
//! core through `lattice_core_adapter`; one whose model carries motion (3D) by
//! the semiclassical solver through `motion_adapter`. Matrices in the public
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

mod harmonics;
mod lattice_core_adapter;
mod motion_adapter;
const NATIVE_PROTOCOL: &str = "atom-lindblad-jsonl/3";
const FULL_MODEL_SCHEMA: &str = "rb87-full/2";

#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Operator {
    real: Vec<f64>,
    imag: Vec<f64>,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Drive {
    omega: f64,
    cos: Operator,
    sin: Operator,
}
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
struct FrequencyCoordinates {
    frequencies:Vec<f64>,
    #[serde(default,rename="frequenciesMHz")]
    frequencies_mhz:Option<Vec<f64>>,
    drive_indices:Vec<Vec<i32>>,
    frame_indices:Vec<Vec<i32>>,
    frame_sectors:Vec<i32>,
}
#[derive(Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Model {
    dimension: usize,
    #[serde(default)]
    states: Vec<String>,
    h_real: Vec<f64>,
    h_imag: Vec<f64>,
    collapse: Vec<Operator>,
    #[serde(default)]
    initial_index: usize,
    initial_real: Option<Vec<f64>>,
    initial_imag: Option<Vec<f64>>,
    #[serde(default)]
    drives: Vec<Drive>,
    #[serde(default)]
    frequency_coordinates:Option<FrequencyCoordinates>,
    /// Motion: the atom moving in 3D in the tweezer the block names, read by the solver's own mapping of the whole line
    /// (motion_adapter).
    #[serde(default)]
    motion:Option<Value>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Options {
    #[serde(default = "default_duration")]
    duration_us: f64,
    #[serde(default = "default_samples")]
    samples: usize,
    /// Absolute population error on the probability (0..1) scale: the
    /// core's fixed tolerance, which a request may only restate.
    #[serde(default = "default_population_tolerance")]
    population_tolerance: f64,
    /// The mean p̄(T) with the trajectory (a mean-only request has it
    /// always).
    #[serde(default = "default_true")]
    include_mean: bool,
    /// Only the mean p̄(T) (no trajectory).
    #[serde(default)]
    mean_only: bool,
    /// The time T (us) of the mean the app reads: 1e5 or 1e6 (100 ms or 1 s,
    /// the standard horizons, both of which a mean run returns); 1 s when
    /// absent.
    #[serde(default = "default_mean_horizon")]
    mean_horizon_us: f64,
    /// The device a motion solve is asked to run on.
    #[serde(default)]
    device: Device,
}
/// A motion solve's device (`options.device`): "gpu" or "cpu", the GPU when absent.
#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Device {
    #[default]
    Gpu,
    Cpu,
}
fn default_duration() -> f64 {
    5.
}
fn default_samples() -> usize {
    200
}
fn default_population_tolerance() -> f64 {
    atom_population_core::lattice::accuracy::POPULATION_TOLERANCE
}
fn default_true() -> bool {
    true
}
fn default_mean_horizon() -> f64 {
    1e6
}
impl Default for Options {
    fn default() -> Self {
        Self {
            duration_us: 5.,
            samples: default_samples(),
            population_tolerance: default_population_tolerance(),
            include_mean: true,
            mean_only: false,
            mean_horizon_us: default_mean_horizon(),
            device: Device::Gpu,
        }
    }
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Request {
    #[serde(default)]
    id: Value,
    #[serde(default)]
    op: Option<String>,
    #[serde(default)]
    model: Option<Model>,
    #[serde(default)]
    model_schema: Option<String>,
    #[serde(default)]
    options: Options,
    #[serde(default)]
    progress: bool,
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
/// worker start-up LAPACK self-check) are operations; anything else is an rb87-full/2 solve,
/// which with `progress` first streams every checkpoint's result as `checkpoint`
/// progress (the same contract, marked `progress`), and a motion solve's stages as
/// `stage` progress (motion_adapter.rs `stage`).
fn respond(request: Request, line: &Value) -> Value {
    let id = request.id;
    match request.op.as_deref() {
        Some("capabilities") => return json!({"id":id,"protocol":NATIVE_PROTOCOL,"capabilities":[FULL_MODEL_SCHEMA]}),
        Some("warmup") => {
            return match lattice_core_adapter::warmup() {
                Ok(()) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"ready":true}),
                Err(error) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":error}),
            }
        }
        Some(_) => return json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":"Unknown native operation"}),
        None => {}
    }
    let stamp = |mut result: Value| {
        result["protocol"] = json!(NATIVE_PROTOCOL);
        result["modelSchema"] = json!(FULL_MODEL_SCHEMA);
        result
    };
    let mut publish = |checkpoint: &Value| {
        if request.progress {
            write_line(&json!({"id":id,"protocol":NATIVE_PROTOCOL,"progress":"checkpoint","result":stamp(checkpoint.clone())}));
        }
    };
    // A motion solve's stages (motion_adapter.rs `stage`), with `progress` only, as `stage` progress: no result.
    let mut staged = |stage: &Value| {
        if request.progress {
            write_line(&json!({"id":id,"protocol":NATIVE_PROTOCOL,"progress":"stage","stage":stage}));
        }
    };
    let result = match (request.model_schema.as_deref(), request.model.as_ref()) {
        (Some(FULL_MODEL_SCHEMA), Some(model)) => match &model.motion {
            Some(_) => motion_adapter::solve(model, line, &request.options, &mut publish, &mut staged),
            None => lattice_core_adapter::solve(model, &request.options, &mut publish),
        },
        (Some(FULL_MODEL_SCHEMA), None) => Err("A solve request requires a model".into()),
        _ => Err(format!("Unsupported native model schema; this worker serves {FULL_MODEL_SCHEMA}")),
    };
    match result {
        Ok(result) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"result":stamp(result)}),
        Err(error) => json!({"id":id,"protocol":NATIVE_PROTOCOL,"error":error}),
    }
}

#[cfg(feature="static-numerics")]
pub fn embedded_source_manifest()->&'static str{include_str!(env!("ATOM_NUMERIC_MANIFEST"))}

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
        let model = json!({"dimension":1,"states":["a"],"hReal":[0],"hImag":[0],"collapse":[]});
        for schema in [Value::Null, json!("generic-lindblad/1")] {
            let out = request(json!({"id":2,"modelSchema":schema,"model":model,"options":{"meanOnly":true}}));
            assert!(out["error"].as_str().unwrap().contains("Unsupported native model schema"), "{out}");
        }
        let out = request(json!({"id":3,"modelSchema":FULL_MODEL_SCHEMA,"model":model}));
        assert!(out["error"].is_string(), "{out}");
    }
    #[test]
    fn a_request_restates_the_fixed_tolerance_and_names_a_finite_grid() {
        assert_eq!(serde_json::from_value::<Options>(json!({})).unwrap().population_tolerance, atom_population_core::lattice::accuracy::POPULATION_TOLERANCE);
        let model = json!({"dimension":1,"states":["a"],"hReal":[0],"hImag":[0],"collapse":[]});
        let solve = |options: Value| request(json!({"id":4,"modelSchema":FULL_MODEL_SCHEMA,"model":model,"options":options}))["error"].as_str().unwrap().to_owned();
        assert!(solve(json!({"meanOnly":true,"populationTolerance":0.001})).contains("populationTolerance is fixed"));
        for samples in [1, 2001] {
            assert!(solve(json!({"samples":samples})).contains("A trajectory has 2 to 2000 samples"), "{samples}");
        }
        assert!(solve(json!({"durationUs":0})).contains("must be a positive finite time"));
        assert!(solve(json!({"durationUs":1.5e7})).contains("The trajectory duration is limited to 10 s (requested 15 s)"));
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
    /// A motion request is a trajectory alone of 3D motion, its trap one of its beams, read by the solver's own mapping
    /// (motion_atom::Request::from_native); the device is the GPU (by default) or the CPU, computed on the CPU.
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
        let device = |name: &str| serde_json::from_value::<Options>(json!({"device":name})).map(|o| o.device);
        assert_eq!((device("gpu").unwrap(), device("cpu").unwrap()), (Device::Gpu, Device::Cpu));
        assert!(device("tpu").is_err());
        assert_eq!(serde_json::from_value::<Options>(json!({})).unwrap().device, Device::Gpu);
    }
    /// A motion result in the one contract (contract §2.2), checkpoints first: the rows before the projection sum to one
    /// (the adapter's trace gate), every published population lies in [0, 1], the sample errors' largest is the estimated
    /// maximum, the device is the CPU with the note a GPU request carries, and no checkpoint mark on the final result.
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
        assert_eq!((result["diagnostics"]["device"].clone(), result["diagnostics"]["deviceNote"].clone()), (json!("cpu"), json!(motion_adapter::GPU_ABSENT)));
        let ledger = &result["diagnostics"]["approximations"];
        assert!(ledger["totals"]["population"]["target"].is_number() && ledger["items"].is_array());
    }
    /// Every atom lost (R9_PUSH: radiation pressure far beyond the trap's force pushes the atoms out within the scene's own 200 us): the loss
    /// one from the output every atom has left by and never decreasing, the rows P (held and in a state) 0 there, T and
    /// the mean velocity null -- no estimate, never zero or the value before --, outside the validated regime, and the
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
        for key in ["temperatureUK", "meanVelocityMps", "meanOccupation"] {
            assert!(["x", "y", "z"].iter().all(|a| motion[key][a].as_array().unwrap()[gone..].iter().all(Value::is_null)), "{key}: {}", motion[key]);
        }
        // No atom held is no output beyond its target: a hint, apart from the flag (the ledger's `hints`).
        let hints = &result["diagnostics"]["approximations"]["hints"];
        assert!(hints.as_array().is_some_and(|h| h.iter().any(|x| x.as_str().is_some_and(|s| s.contains("无原子留在光阱中")))), "{hints}");
    }
}
