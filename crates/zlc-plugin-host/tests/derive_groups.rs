//! Derive's groups through the real host and Runtime: what reaches Runtime is taken.
//! Needs ZLC_PLUGIN_PYTHON. The numbers against raw arrays are python_derive_groups.py's.
mod support;

use std::path::PathBuf;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use zlc_core::{AnyBuffer, DType, OwnedBuffer};
use zlc_core::control::{Origin, SafeActions};
use zlc_core::dataset::{DataBlock, Validity};
use zlc_core::runtime::{Bundle, Declaration, Front, Input, Publication, Runtime, SignalDescription, Storage};
use zlc_core::schema::{Axis, Coordinates, DatasetSchema, Domain, DomainRole, ValidityContract, ValueSchema};
use zlc_core::store::{DatasetStore, Placement};
use zlc_plugin_host::{HostConfig, HostEvent, PluginHost, RunRequest};

type Host = (PluginHost, Runtime, mpsc::Receiver<HostEvent>);

fn host() -> Option<Host> {
    let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else {
        eprintln!("ZLC_PLUGIN_PYTHON is not set: skipping the plugin process test");
        return None;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = HostConfig { python: python.into(), python_path: vec![root.join("../../science/src"), root.join("tests/plugins")],
        packages: vec!["zlc_atom".into(), "zlc_test_plugins".into()], memory_limit_mib: Some(4096) };
    let (runtime, safe) = (Runtime::new(), SafeActions::new());
    let (sender, events) = mpsc::channel();
    let sender = std::sync::Mutex::new(sender);
    let host = PluginHost::new(config, runtime.clone(), safe, move |event| { let _ = sender.lock().unwrap().send(event); }).unwrap();
        support::install(&host).unwrap();
    Some((host, runtime, events))
}

fn request(values: Value, source: Option<&str>, outputs: &[(&str, &str)]) -> RunRequest {
    RunRequest { prepared: None, device_labels: Default::default(), device_units: Default::default(), values, devices: Default::default(), shared: Default::default(), reads: Default::default(), origin: Origin::Operator,
        resources: json!({}), source_signal: source.map(str::to_owned), run_directory: None,
        outputs: outputs.iter().map(|(name, signal)| ((*name).to_owned(), (*signal).to_owned())).collect(), record_devices: false }
}

/// What comes by itself, once it has.
fn awaited<T>(what: &str, seconds: u64, come: impl Fn() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(seconds);
    loop {
        if let Some(come) = come() { return come; }
        assert!(Instant::now() < deadline, "{what}");
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn published(runtime: &Runtime, signal: &str) -> SignalDescription {
    awaited(&format!("{signal} was not published"), 30, || runtime.signals().into_iter().rev().find(|item| &*item.signal == signal && item.published))
}

fn await_end(events: &mpsc::Receiver<HostEvent>, wanted: &[&str]) {
    let mut left: Vec<String> = wanted.iter().map(|run| (*run).to_owned()).collect();
    while !left.is_empty() {
        match events.recv_timeout(Duration::from_secs(60)).expect("run events") {
            HostEvent::RunFinished { run, outcome, error, .. } if left.contains(&run) => {
                assert_eq!(outcome, "completed", "{error:?}");
                left.retain(|item| *item != run);
            }
            HostEvent::Failed { reason, .. } => panic!("plugin failed: {reason}"),
            _ => {}
        }
    }
}

fn floats(values: &AnyBuffer) -> Vec<f64> {
    let AnyBuffer::F64(values) = values else { panic!("dtype") };
    values.as_slice().to_vec()
}

/// (segments, each segment's Repeat origin with its values, written cells, a sigma stated).
fn dataset(latest: &Publication) -> (usize, Vec<([usize; 2], Vec<f64>)>, usize, bool) {
    let dataset = latest.canonical().expect("finite dataset");
    let mut segments: Vec<_> = dataset.segments().map(|segment| (segment.origin(), floats(segment.data().values()))).collect();
    segments.sort_by_key(|(origin, _)| *origin);
    let sigma = dataset.segments().all(|segment| segment.data().sigma().is_some());
    (dataset.segment_count(), segments, dataset.written_cells(), sigma)
}

#[test]
fn groups_reach_runtime_as_write_once_placements_beside_a_per_event_latest() {
    let Some((host, runtime, events)) = host() else { return };
    let variables = json!([
        {"name": "a", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["repeat", "Site"], "by": "repeat", "every": 2},
        {"name": "b", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["Site"]},
    ]);
    let source = "@logic/repeater/counts";
    host.open("repeater", "repeater", json!({}), json!({})).unwrap();
    let repeater = host.start_run("repeater", request(json!({"repeats": 5, "points": 2, "pause": 0.1}), None, &[("counts", source)])).unwrap();
    published(&runtime, source);
    // Live: a follows the running source, one cell an event.
    let outputs = [("a", "@logic/live/a"), ("b", "@logic/live/b")];
    host.open("live", "derive", json!({}), json!({})).unwrap();
    let live = host.start_run("live", request(json!({"variables": variables}), Some(source), &outputs)).unwrap();
    await_end(&events, &[&repeater, &live]);

    let a = published(&runtime, "@logic/live/a");
    assert!(a.finite && a.sealed);
    let latest = runtime.read_latest(&a.generation, "@logic/live/a").unwrap();
    let (segments, placed, written, sigma) = dataset(&latest);
    // Three groups each closed in a commit of its own, and b was in every other commit alone.
    assert_eq!((segments, written), (3, 6));
    assert!(sigma, "a mean states its standard error");
    let expected = [[5.1, 6.1], [25.1, 26.1], [40.1, 41.1]];
    for (row, (origin, values)) in placed.iter().enumerate() {
        assert_eq!(*origin, [row, 0]);
        for (point, want) in expected[row].iter().enumerate() {
            assert!((values[point] - want).abs() < 1e-12, "{values:?}");
        }
    }
    // The per-event output stays Latest, an event per delivery.
    let b = published(&runtime, "@logic/live/b");
    assert!(!b.finite);
    let last = runtime.read_latest(&b.generation, "@logic/live/b").unwrap();
    assert_eq!(last.key().ordinal, Some(9), "b follows its source's ordinals");
    assert!(last.data().unwrap().sigma().is_none());

    // Sealed: the whole dataset is one delivery and one commit, the same numbers.
    let only = json!([variables[0]]);
    let outputs = [("a", "@logic/sealed/a")];
    host.open("sealed", "derive", json!({}), json!({})).unwrap();
    let sealed = host.start_run("sealed", request(json!({"variables": only}), Some(source), &outputs)).unwrap();
    await_end(&events, &[&sealed]);
    let a = published(&runtime, "@logic/sealed/a");
    let latest = runtime.read_latest(&a.generation, "@logic/sealed/a").unwrap();
    let (segments, placed, written, sigma) = dataset(&latest);
    assert_eq!((segments, written), (1, 6));
    assert!(sigma);
    let flat: Vec<f64> = expected.iter().flatten().copied().collect();
    for (got, want) in placed[0].1.iter().zip(&flat) {
        assert!((got - want).abs() < 1e-12, "{:?}", placed[0].1);
    }
    host.shutdown();
}

/// What a finite output holds, by (Repeat row, Point row) of its segments: rows x points x sites
/// values, and how many segments were written.
fn plane(runtime: &Runtime, signal: &str) -> (Vec<f64>, Vec<f64>, usize, usize) {
    let item = published(runtime, signal);
    assert!(item.finite && item.sealed, "{signal}");
    let latest = runtime.read_latest(&item.generation, signal).unwrap();
    let dataset = latest.canonical().expect("finite dataset");
    let schema = dataset.schema();
    let [rows, points, cells] = [schema.domain(DomainRole::Repeat), schema.domain(DomainRole::Point), schema.domain(DomainRole::Cell)].map(|domain| domain.physical_shape().iter().product::<usize>());
    let (mut values, mut sigmas) = (vec![f64::NAN; rows * points * cells], vec![f64::NAN; rows * points * cells]);
    for segment in dataset.segments() {
        let [row, point] = segment.origin();
        let block = floats(segment.data().values());
        let (high, wide) = (segment.data().schema().domain(DomainRole::Repeat).physical_shape()[0], segment.data().schema().domain(DomainRole::Point).physical_shape()[0]);
        assert_eq!(block.len(), high * wide * cells);
        for r in 0..high {
            for p in 0..wide {
                for c in 0..cells {
                    let (from, to) = ((r * wide + p) * cells + c, ((row + r) * points + point + p) * cells + c);
                    assert!(values[to].is_nan(), "{signal} wrote a cell twice");
                    values[to] = block[from];
                    if let Some(sigma) = segment.data().sigma() { sigmas[to] = sigma.as_slice()[from]; }
                }
            }
        }
    }
    (values, sigmas, dataset.segment_count(), rows)
}

fn close(got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(want) { assert!((got - want).abs() < 1e-9, "{got} against {want}"); }
}

/// The repeater's source, sealed; each `(node, variables, outputs)` running while it publishes.
/// Then the same variables over what it sealed, as `<node>_sealed`.
fn both_routes(host: &PluginHost, events: &mpsc::Receiver<HostEvent>, runtime: &Runtime, values: Value, node: &str, variables: &Value, outputs: &[&str]) {
    // Its own name: a node run again leaves its last generation standing until it publishes.
    let source = &format!("@logic/repeater_{node}/counts");
    let source = source.as_str();
    let named = |node: &str| outputs.iter().map(|name| ((*name).to_owned(), format!("@logic/{node}/{name}"))).collect::<Vec<_>>();
    let start = |node: &str| {
        let names = named(node);
        let names: Vec<(&str, &str)> = names.iter().map(|(name, signal)| (name.as_str(), signal.as_str())).collect();
        host.start_run(node, request(json!({"variables": variables}), Some(source), &names)).unwrap()
    };
    // Open before the source runs: a source sealed before its reader starts is one delivery, not the live route.
    let sealed_node = format!("{node}_sealed");
    host.open(node, "derive", json!({}), json!({})).unwrap();
    host.open(&sealed_node, "derive", json!({}), json!({})).unwrap();
    if host.instances().iter().all(|(name, _, _)| name != "repeater") { host.open("repeater", "repeater", json!({}), json!({})).unwrap(); }
    let repeater = host.start_run("repeater", request(values, None, &[("counts", source)])).unwrap();
    published(runtime, source);
    let live = start(node);
    await_end(events, &[&repeater, &live]);
    let sealed = start(&sealed_node);
    await_end(events, &[&sealed]);
}

#[test]
fn a_point_axis_group_closes_per_kept_repeat_on_both_routes() {
    let Some((host, runtime, events)) = host() else { return };
    let variables = json!([{"name": "a", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["duration"], "by": "duration", "every": 2}]);
    both_routes(&host, &events, &runtime, json!({"repeats": 2, "points": 5, "pause": 0.01}), "points", &variables, &["a"]);
    let (values, sigmas, segments, rows) = plane(&runtime, "@logic/points/a");
    // Each kept repeat's groups (p 0-1, 2-3, 4), site by site; each closed by itself, the last one full at one point.
    assert_eq!((segments, rows), (6, 2));
    let want: Vec<f64> = [0.0, 10.0].iter().flat_map(|r| [0.5, 2.5, 4.0].map(|p| r + p)).flat_map(|v| [0.0, 0.1, 0.2].map(|c| v + c)).collect();
    close(&values, &want);
    let half = (0.5f64 / 2.0).sqrt();
    assert!((sigmas[0] - half).abs() < 1e-9 && sigmas[6].is_nan(), "two points state their standard error; one has none: {sigmas:?}");
    let (sealed, _sigmas, segments, _rows) = plane(&runtime, "@logic/points_sealed/a");
    assert_eq!(segments, 1, "a sealed source is one delivery and one commit");
    close(&sealed, &want);
    host.shutdown();
}

#[test]
fn one_delivery_that_closes_two_rectangles_makes_two_commits() {
    let Some((host, runtime, events)) = host() else { return };
    let variables = json!([{"name": "a", "terms": [{"of": "counts"}], "statistic": "sum", "over": ["duration"], "by": "duration", "every": 2}]);
    // The fourth publication closes (0, 0), (0, 1) and (1, 0): rows of different lengths; the last one (1, 1).
    let places = "[[0,0,1,1],[0,3,1,1],[1,0,1,1],[0,1,2,2],[1,3,1,1]]";
    both_routes(&host, &events, &runtime, json!({"repeats": 2, "points": 4, "pause": 0.1, "places": places}), "many", &variables, &["a"]);
    let (values, _sigmas, segments, rows) = plane(&runtime, "@logic/many/a");
    assert_eq!((segments, rows), (3, 2), "the rectangles, then the last group");
    let want: Vec<f64> = [0.0, 10.0].iter().flat_map(|r| [2.0 * r + 1.0, 2.0 * r + 5.0]).flat_map(|v| [0.0, 0.2, 0.4].map(|c| v + c)).collect();
    close(&values, &want);
    close(&plane(&runtime, "@logic/many_sealed/a").0, &want);
    host.shutdown();
}

#[test]
fn a_group_of_groups_closes_with_what_it_reads() {
    let Some((host, runtime, events)) = host() else { return };
    let variables = json!([
        {"name": "a", "publish": false, "terms": [{"of": "counts"}], "statistic": "mean", "over": ["repeat"], "by": "repeat", "every": 2},
        {"name": "b", "terms": [{"of": "a"}], "statistic": "mean", "over": ["repeat", "Site"], "by": "repeat", "every": 2},
    ]);
    both_routes(&host, &events, &runtime, json!({"repeats": 7, "points": 2, "pause": 0.01}), "second", &variables, &["b"]);
    let (values, sigmas, segments, rows) = plane(&runtime, "@logic/second/b");
    // a: repeats 0-1, 2-3, 4-5, 6; b: a's 0-1 (repeats 0-3), a's 2-3: a mean of two means, 45 and 60; site mean 0.1.
    assert_eq!((segments, rows), (2, 2));
    let want = [15.1, 16.1, 52.6, 53.6];
    close(&values, &want);
    assert!(sigmas.iter().all(|sigma| sigma.is_finite() && *sigma > 0.0), "{sigmas:?}");
    let (sealed, sealed_sigmas, _segments, _rows) = plane(&runtime, "@logic/second_sealed/b");
    close(&sealed, &want);
    close(&sealed_sigmas, &sigmas);
    host.shutdown();
}

#[test]
fn a_repeat_group_beside_a_kept_repeat_axis_closes_by_its_own_axis() {
    let Some((host, runtime, events)) = host() else { return };
    let variables = json!([{"name": "a", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["repeat", "Site"], "by": "repeat", "every": 2}]);
    for (node, slow) in [("fast", false), ("slow", true)] {
        both_routes(&host, &events, &runtime, json!({"repeats": 5, "points": 2, "shots": 2, "shots_slow": slow, "pause": 0.005}), node, &variables, &["a"]);
        let (values, _sigmas, _segments, rows) = plane(&runtime, &format!("@logic/{node}/a"));
        assert_eq!(rows, 6, "three groups of repeat beside two shots");
        // Group means of r (0-1, 2-3, 4) x 10 + shot x 100 + p + site mean 0.1, each in its group whole.
        let order: Vec<(f64, f64)> = if slow { [0.0, 100.0].iter().flat_map(|s| [5.0, 25.0, 40.0].map(|r| (r, *s))).collect() }
                                     else { [5.0, 25.0, 40.0].iter().flat_map(|r| [0.0, 100.0].map(|s| (*r, s))).collect() };
        let want: Vec<f64> = order.iter().flat_map(|(r, s)| [0.1, 1.1].map(|p| r + s + p)).collect();
        close(&values, &want);
        close(&plane(&runtime, &format!("@logic/{node}_sealed/a")).0, &want);
    }
    host.shutdown();
}

/// What a panel makes of a run with a set number of shots is published whole each time, and holds what it held before:
/// its groups are answered from each publication alone, and published whole too.
#[test]
fn groups_of_a_dataset_published_whole_again_are_answered_anew() {
    let Some((host, runtime, _events)) = host() else { return };
    let (source, made) = ("@logic/panel-1/roi_sites", "@logic/groups/a");
    let axis = |name: &str, len: usize| Axis::new(name.into(), name.into(), name.into(), Coordinates::Index { origin: 0, len }, None, None, None, None).unwrap();
    let schema = |repeats: usize| DatasetSchema::new(Domain::dense(vec![repeats], vec![axis("repeat", repeats)]).unwrap(), Domain::new(vec![1], vec![], vec![]).unwrap(),
        Domain::dense(vec![2], vec![axis("site", 2)]).unwrap(), ValueSchema::new(DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap();
    let region = runtime.begin("panel-1", vec![Declaration { signal: source.into(), schema: schema(4), storage: Storage::Snapshot }], json!({})).unwrap();
    let publish = |repeats: usize| {
        let values = (0..repeats).flat_map(|repeat| [0.0, 0.5].map(|site| repeat as f64 * 10.0 + site)).collect::<Vec<_>>();
        let block = DataBlock::new(schema(repeats), OwnedBuffer::from_vec(values).into(), Validity::Uniform(true), None).unwrap();
        let snapshot = DatasetStore::new(schema(4)).commit(vec![Placement::new([0, 0], [repeats, 1], block).unwrap()]).unwrap();
        runtime.commit(&region, &Bundle { inputs: vec![Input::Dataset { signal: source.into(), ordinal: Some(repeats as u64), snapshot }], metadata: json!({}), parents: vec![] }).unwrap();
    };
    let variables = json!([{"name": "a", "terms": [{"of": "roi_sites"}], "statistic": "mean", "over": ["repeat"], "by": "repeat", "every": 2}]);
    publish(1);
    host.open("groups", "derive", json!({}), json!({})).unwrap();
    host.start_run("groups", request(json!({"variables": variables}), Some(source), &[("a", made)])).unwrap();
    for (repeats, want) in [(1, [Some(0.0), Some(0.5), None, None]), (3, [Some(5.0), Some(5.5), Some(20.0), Some(20.5)]), (4, [Some(5.0), Some(5.5), Some(25.0), Some(25.5)])] {
        if repeats > 1 { publish(repeats); }
        awaited(&format!("{repeats} repeats were not answered"), 30, || runtime.newest(made).filter(|key| key.ordinal == Some(repeats as u64)));
        let run = runtime.signals().into_iter().find(|item| &*item.signal == made).unwrap().generation;
        let latest = runtime.read_latest(&run, made).unwrap();
        assert_eq!((latest.storage(), latest.canonical().unwrap().segment_count(), latest.canonical().unwrap().holes()), (Storage::Snapshot, 1, 0));
        let block = latest.canonical().unwrap().segments().next().unwrap().data().clone();
        let valid = match block.validity() { Validity::Uniform(valid) => vec![*valid; 4], Validity::Mask(mask) => mask.as_slice().to_vec() };
        assert_eq!(floats(block.values()).into_iter().zip(valid).map(|(value, valid)| valid.then_some(value)).collect::<Vec<_>>(), want);
    }
    host.shutdown();
}

/// Of a run that was stopped early a processor started afterwards is given what the run got over, and what it makes
/// of that stands where a processor that ran beside it would have put it.
#[test]
fn a_run_that_was_stopped_early_is_worked_out_as_far_as_it_got() {
    let Some((host, runtime, events)) = host() else { return };
    let source = "@logic/scan/counts";
    let axis = |name: &str, len: usize| Axis::new(name.into(), name.into(), name.into(), Coordinates::Index { origin: 0, len }, None, None, None, None).unwrap();
    let schema = |repeats: usize, points: usize| DatasetSchema::new(Domain::dense(vec![repeats], vec![axis("repeat", repeats)]).unwrap(),
        Domain::dense(vec![points], vec![axis("point", points)]).unwrap(), Domain::dense(vec![2], vec![axis("site", 2)]).unwrap(),
        ValueSchema::new(DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap();
    // Three shots of a thousand, each of the first two points of four.
    let scan = runtime.begin("scan", vec![Declaration { signal: source.into(), schema: schema(1000, 4), storage: Storage::Finite }], json!({})).unwrap();
    for shot in 0..3 {
        let values = [0.0, 1.0, 2.0, 3.0].map(|value| shot as f64 * 10.0 + value).to_vec();
        let data = DataBlock::new(schema(1, 2), OwnedBuffer::from_vec(values).into(), Validity::Uniform(true), None).unwrap();
        runtime.commit(&scan, &Bundle { inputs: vec![Input::Event { signal: source.into(), ordinal: shot as u64, data, origin: Some([shot, 0]), shot_time: None }],
            metadata: json!({}), parents: vec![] }).unwrap();
    }
    runtime.seal(&scan, json!({"reason": "operator stop"})).unwrap();
    let variables = json!([
        {"name": "shots", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["site"]},
        {"name": "pairs", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["repeat", "site"], "by": "repeat", "every": 2},
    ]);
    let outputs = [("shots", "@logic/after/shots"), ("pairs", "@logic/after/pairs")];
    host.open("after", "derive", json!({}), json!({})).unwrap();
    let after = host.start_run("after", request(json!({"variables": variables}), Some(source), &outputs)).unwrap();
    await_end(&events, &[&after]);

    let rows = |schema: &DatasetSchema| [DomainRole::Repeat, DomainRole::Point].map(|role| schema.domain(role).size());
    let shots = runtime.read_latest(&published(&runtime, "@logic/after/shots").generation, "@logic/after/shots").unwrap();
    let block = shots.data().expect("one event of all the shots taken");
    assert_eq!(rows(block.schema()), [3, 2]);
    close(&floats(block.values()), &[0.5, 2.5, 10.5, 12.5, 20.5, 22.5]);
    let pairs = runtime.read_latest(&published(&runtime, "@logic/after/pairs").generation, "@logic/after/pairs").unwrap();
    let dataset = pairs.canonical().expect("a finite dataset");
    assert_eq!(rows(dataset.schema()), [500, 4], "placed in what the run set out to take");
    let mut placed: Vec<_> = dataset.segments().map(|at| (at.origin(), floats(at.data().values())[..2].to_vec())).collect();
    placed.sort_by_key(|(origin, _)| *origin);
    assert_eq!(placed, [([0, 0], vec![5.5, 7.5]), ([1, 0], vec![20.5, 22.5])]);
    host.shutdown();
}

/// A slow clock on a running source: the signal is known from the first delivery, the source
/// stays live on a board beside it, and each closed group shows.
#[test]
fn a_group_on_a_running_source_holds_no_board_back() {
    let Some((host, runtime, events)) = host() else { return };
    let source = "@logic/repeater/counts";
    host.open("repeater", "repeater", json!({}), json!({})).unwrap();
    let repeater = host.start_run("repeater", request(json!({"repeats": 8, "points": 2, "pause": 0.1}), None, &[("counts", source)])).unwrap();
    let scan = published(&runtime, source);
    let variables = json!([{"name": "a", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["repeat", "Site"], "by": "repeat", "every": 3}]);
    host.open("groups", "derive", json!({}), json!({})).unwrap();
    let groups = host.start_run("groups", request(json!({"variables": variables}), Some(source), &[("a", "@logic/groups/a")])).unwrap();
    // Declared before its first group closes, six events on.
    let signal = awaited("not declared", 5, || runtime.signals().into_iter().find(|item| &*item.signal == "@logic/groups/a"));
    let requests = [(scan.generation.clone(), std::sync::Arc::<str>::from(source), None), (signal.generation.clone(), std::sync::Arc::<str>::from("@logic/groups/a"), None)];
    let mut front = Front::default();
    let (mut behind, mut reads, mut groups_seen) = (0, 0, std::collections::BTreeSet::new());
    while runtime.signals().into_iter().rev().find(|item| &*item.signal == source).is_some_and(|item| !item.sealed) {
        let answer = runtime.read_coherent_views(&requests, &mut front);
        let newest = runtime.read_latest(&scan.generation, source).unwrap().key().ordinal.unwrap();
        let shown = answer[0].as_ref().map(|read| read.key().ordinal.unwrap()).unwrap_or(0);
        if newest > shown + 1 { behind += 1; }
        reads += 1;
        if let Ok(read) = &answer[1] { groups_seen.insert(read.key().ordinal.unwrap()); }
        std::thread::sleep(Duration::from_millis(10));
    }
    await_end(&events, &[&repeater, &groups]);
    assert!(reads > 50);
    assert!(behind * 20 < reads, "the source is live: behind by more than an event in {behind} of {reads} reads");
    assert!(groups_seen.len() >= 2, "each closed group shows: {groups_seen:?}");
    host.shutdown();
}

#[test]
fn a_monitor_gives_one_latest_event_per_group_and_its_seal_the_partial_one() {
    let Some((host, runtime, events)) = host() else { return };
    let source = "@logic/repeater/counts";
    host.open("repeater", "repeater", json!({}), json!({})).unwrap();
    let repeater = host.start_run("repeater", request(json!({"repeats": 7, "monitor": true, "pause": 0.1}), None, &[("counts", source)])).unwrap();
    published(&runtime, source);
    let variables = json!([{"name": "a", "terms": [{"of": "counts"}], "statistic": "mean", "over": ["repeat"], "by": "repeat", "every": 3}]);
    host.open("groups", "derive", json!({}), json!({})).unwrap();
    let groups = host.start_run("groups", request(json!({"variables": variables}), Some(source), &[("a", "@logic/groups/a")])).unwrap();
    await_end(&events, &[&repeater, &groups]);
    let a = published(&runtime, "@logic/groups/a");
    assert!(!a.finite && a.sealed);
    let latest = runtime.read_latest(&a.generation, "@logic/groups/a").unwrap();
    // Groups 0, 1 by ordinal (shots 0-2, 3-5), then shot 6 alone at the seal.
    assert_eq!(latest.key().ordinal, Some(2));
    let values = floats(latest.data().unwrap().values());
    assert!((values[0] - 60.0).abs() < 1e-12, "{values:?}");
    host.shutdown();
}
