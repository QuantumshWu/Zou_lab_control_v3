//! Line D's readout chain through the host: a recorded finite site-frame run
//! (zlc_atom_fixtures.fixture_frames, the v2 known-truth fixture), Occupancy
//! reading it with a saved Calibration, Frame Survival reading Occupancy.
//! Needs ZLC_PLUGIN_PYTHON, ZLC_ATOM_FIXTURE (the fixture NPZ) and
//! ZLC_ATOM_CALIBRATION (its calibration JSON); ZLC_ATOM_OUT, when set, receives
//! every committed segment for comparison with v2 (runs/v2port/D_tools).
mod support;

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Duration;

use serde_json::json;
use zlc_core::dataset::Validity;
use zlc_core::control::{Origin, SafeActions};
use zlc_core::runtime::{DeliveryPolicy, ReadMode, Runtime, RuntimeError, Start};
use zlc_plugin_host::{HostConfig, HostEvent, PluginHost, RunRequest};

const FRAMES: &str = "@logic/camera_measurement/frames";
const OCCUPIED: &str = "@logic/occupancy1/occupied";
const SURVIVAL: &str = "@logic/frame_survival1/survival";

struct Chain { host: PluginHost, runtime: Runtime, events: mpsc::Receiver<HostEvent>, fixture: String, calibration: String }

fn request(values: serde_json::Value, resources: serde_json::Value, source: Option<&str>, outputs: &[(&str, &str)]) -> RunRequest {
    RunRequest { prepared: None, device_labels: Default::default(), device_units: Default::default(), values, devices: Default::default(), shared: Default::default(), reads: Default::default(), origin: Origin::Operator, resources,
        source_signal: source.map(str::to_owned), run_directory: None,
        outputs: outputs.iter().map(|(output, signal)| (output.to_string(), signal.to_string())).collect(), record_devices: false }
}

fn chain() -> Option<Chain> {
    let (Some(python), Some(fixture), Some(calibration)) = (std::env::var_os("ZLC_PLUGIN_PYTHON"),
        std::env::var("ZLC_ATOM_FIXTURE").ok(), std::env::var("ZLC_ATOM_CALIBRATION").ok()) else {
        eprintln!("ZLC_PLUGIN_PYTHON, ZLC_ATOM_FIXTURE or ZLC_ATOM_CALIBRATION is not set: skipped"); return None;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let python_path = vec![root.join("../../science/src"), root.join("tests/plugins")];
    let (runtime, safe) = (Runtime::new(), SafeActions::new());
    let (sender, events) = mpsc::channel();
    let sender = std::sync::Mutex::new(sender);
    let host = PluginHost::new(HostConfig { python: python.into(), python_path,
        packages: vec!["zlc_atom".into(), "zlc_atom_fixtures".into()], memory_limit_mib: Some(4096) },
        runtime.clone(), safe, move |event| { let _ = sender.lock().unwrap().send(event); }).unwrap();
    support::install(&host).unwrap();
    host.open("camera_measurement", "fixture_frames", json!({}), json!({})).unwrap();
    host.open("occupancy1", "occupancy", json!({}), json!({})).unwrap();
    host.open("frame_survival1", "frame_survival", json!({}), json!({})).unwrap();
    Some(Chain { host, runtime, events, fixture, calibration })
}

impl Chain {
    fn camera(&self, hold_seconds: f64) -> RunRequest {
        request(json!({"path": self.fixture, "hold_seconds": hold_seconds}), json!({}), None, &[("frames", FRAMES)])
    }
    fn occupancy(&self) -> RunRequest {
        request(json!({"model_kind": "default"}), json!({"calibrations": [{"path": self.calibration, "frames": ["rest"]}]}), Some(FRAMES),
            &[("counts", "@logic/occupancy1/counts"), ("occupied", OCCUPIED), ("frame_judged", "@logic/occupancy1/frame_judged")])
    }
    fn survival(&self) -> RunRequest {
        request(json!({"selection": "all", "pairs": [], "custom_pairs": []}), json!({}), Some(OCCUPIED), &[("survival", SURVIVAL)])
    }
}

/// As the board runs the chain: both processors are started first, and the camera then runs twice, waiting for
/// neither. Every run of each is made of its source's run from the first cycle to the last.
#[test]
fn a_followed_chain_reads_every_run_from_its_first_cycle() {
    let Some(chain) = chain() else { return };
    let outputs = [(OCCUPIED, FRAMES), (SURVIVAL, OCCUPIED)].map(|(signal, source)|
        (chain.runtime.follow(signal, false, ReadMode::Event, DeliveryPolicy::Follow, Start::Next).unwrap(), signal, source));
    chain.host.follow("frame_survival1", chain.survival()).unwrap();
    chain.host.follow("occupancy1", chain.occupancy()).unwrap();
    let (mut ended, mut camera) = (0, chain.host.start_run("camera_measurement", chain.camera(0.0)).unwrap());
    let mut cameras = 1;
    while ended < 6 {
        match chain.events.recv_timeout(Duration::from_secs(120)).expect("run events") {
            HostEvent::RunFinished { run, outcome, error, .. } => {
                assert_eq!(outcome, "completed", "{run}: {error:?}");
                ended += 1;
                if run == camera && cameras < 2 { camera = chain.host.start_run("camera_measurement", chain.camera(0.0)).unwrap(); cameras += 1; }
            }
            HostEvent::Failed { reason, .. } => panic!("plugin failed: {reason}"),
            _ => {}
        }
    }
    for (output, signal, source) in &outputs {
        let runs = [0, 1].map(|_| {
            let run = output.next(Duration::from_secs(5)).unwrap().expect("a run of it");
            let mut cycles = Vec::new();
            loop {
                match run.next(Duration::from_secs(5)) {
                    Ok(Some(delivery)) => for event in delivery.publications.iter() {
                        let parent = event.event().parents.iter().find(|parent| parent.key.signal.as_ref() == *source).expect("made of its source");
                        cycles.push((parent.key.generation, parent.key.ordinal, event.data().unwrap().values().as_bytes().to_vec()));
                    },
                    Err(RuntimeError::Sealed | RuntimeError::UnknownGeneration) => break cycles,
                    other => panic!("{signal}: {}", other.err().map(|error| error.to_string()).unwrap_or("silent".into())),
                }
            }
        });
        for cycles in &runs {
            assert_eq!(cycles.iter().map(|cycle| cycle.1).collect::<Vec<_>>(), (0..60).map(Some).collect::<Vec<_>>(), "{signal}");
            assert!(cycles.iter().all(|cycle| cycle.0 == cycles[0].0), "{signal}: of one run of its source");
        }
        assert_ne!(runs[0][0].0, runs[1][0].0);
        assert!(runs[0].iter().zip(&runs[1]).all(|(one, two)| one.2 == two.2), "{signal}: the same frames, the same answer");
    }
    chain.host.shutdown();
}

#[test]
fn occupancy_and_frame_survival_read_a_finite_site_frame_run() {
    let Some(chain) = chain() else { return };
    let Chain { host, runtime, events, .. } = &chain;
    let published = |name: &str| loop {
        if let Some(item) = runtime.signals().into_iter().rev().find(|item| item.signal.as_ref() == name && item.published) {
            break item;
        }
        std::thread::sleep(Duration::from_millis(20));
    };

    let source = host.start_run("camera_measurement", chain.camera(3.0)).unwrap();
    published(FRAMES);
    let occupancy = host.start_run("occupancy1", chain.occupancy()).unwrap();
    published(OCCUPIED);
    let survival = host.start_run("frame_survival1", chain.survival()).unwrap();

    let mut outcomes = std::collections::BTreeMap::new();
    while outcomes.len() < 3 {
        match events.recv_timeout(Duration::from_secs(120)).expect("run events") {
            HostEvent::RunFinished { run, outcome, error, .. } => { outcomes.insert(run, (outcome, error)); }
            HostEvent::Failed { reason, .. } => panic!("plugin failed: {reason}"),
            _ => {}
        }
    }
    for run in [&source, &occupancy, &survival] {
        let (outcome, error) = &outcomes[run];
        assert_eq!(outcome, "completed", "{run}: {error:?}");
    }

    let out = std::env::var("ZLC_ATOM_OUT").ok().map(PathBuf::from);
    for (signal, cells) in [("@logic/occupancy1/counts", 180), (OCCUPIED, 180), (SURVIVAL, 180)] {
        let item = published(signal);
        assert!(item.finite && item.sealed, "{signal} is a sealed finite dataset");
        let latest = runtime.read_latest(&item.generation, signal).unwrap();
        let dataset = latest.canonical().expect("finite dataset");
        assert_eq!((dataset.written_cells(), dataset.total_cells()), (cells, cells), "{signal}: every cycle placed");
        let Some(out) = &out else { continue };
        let name = signal.rsplit('/').next().unwrap();
        std::fs::create_dir_all(out).unwrap();
        let mut manifest = Vec::new();
        for (index, segment) in dataset.segments().enumerate() {
            let data = segment.data();
            std::fs::write(out.join(format!("{name}.{index}.values")), data.values().as_bytes()).unwrap();
            let validity = match data.validity() {
                Validity::Uniform(valid) => json!(valid),
                Validity::Mask(mask) => {
                    std::fs::write(out.join(format!("{name}.{index}.valid")), mask.as_bytes()).unwrap();
                    json!("mask")
                }
            };
            manifest.push(json!({"origin": segment.origin(), "extent": segment.extent(),
                                 "dtype": format!("{:?}", data.dtype()), "validity": validity}));
        }
        std::fs::write(out.join(format!("{name}.json")), serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();
    }

    // Started on the sealed source, Occupancy evaluates its whole dataset in one
    // delivery (v2's frozen processor): the counts it followed, cell for cell.
    let counts = "@logic/occupancy1/counts";
    let followed = runtime.read_latest(&published(counts).generation, counts).unwrap();
    let frozen = host.start_run("occupancy1", chain.occupancy()).unwrap();
    let (outcome, error) = loop {
        match events.recv_timeout(Duration::from_secs(120)).expect("run events") {
            HostEvent::RunFinished { run, outcome, error, .. } if run == frozen => break (outcome, error),
            HostEvent::Failed { reason, .. } => panic!("plugin failed: {reason}"),
            _ => {}
        }
    };
    assert_eq!(outcome, "completed", "{error:?}");
    let again = runtime.signals().into_iter().rev().find(|item| item.signal.as_ref() == counts && item.generation.id() != followed.key().generation)
        .expect("the frozen run's counts");
    let again = runtime.read_latest(&again.generation, counts).unwrap();
    let cells = |dataset: &zlc_core::store::Snapshot| {
        let mut cells = std::collections::BTreeMap::new();
        for segment in dataset.segments() {
            let ([repeat, point], [repeats, points]) = (segment.origin(), segment.extent());
            let bytes = segment.data().values().as_bytes();
            let per = bytes.len() / (repeats * points);
            for r in 0..repeats { for p in 0..points { cells.insert((repeat + r, point + p), bytes[(r * points + p) * per..][..per].to_vec()); } }
        }
        cells
    };
    let (followed, again) = (cells(followed.canonical().unwrap()), cells(again.canonical().unwrap()));
    assert_eq!(followed.len(), 180);
    assert!(followed == again, "the frozen counts differ from the followed ones");
    host.shutdown();
}
