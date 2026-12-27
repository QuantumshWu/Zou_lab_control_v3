//! A processor that follows its source (`PluginHost::follow`): a run of it on every run of the
//! source, each from that run's first event, whatever the application is doing meanwhile. The
//! source is begun in the Runtime itself, the processor in a plugin process (needs ZLC_PLUGIN_PYTHON).
mod support;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use zlc_core::control::{Origin, SafeActions};
use zlc_core::dataset::{DataBlock, Validity};
use zlc_core::runtime::{Bundle, Declaration, DeliveryPolicy, Follower, Front, Generation, GenerationId, Input, ReadMode, Runtime, RuntimeError, Start, Storage, Subscription};
use zlc_core::schema::{Axis, Coordinates, DatasetSchema, Domain, DomainRole, ValidityContract, ValueSchema};
use zlc_core::store::{DatasetStore, Placement, Snapshot};
use zlc_core::{AnyBuffer, DType, OwnedBuffer};
use zlc_plugin_host::{HostConfig, HostEvent, PluginHost, RunRequest};

const FRAMES: &str = "@logic/camera/frames";
const DOUBLED: &str = "@logic/doubler/doubled";
const LONG: Duration = Duration::from_secs(60);

struct Bench { host: PluginHost, runtime: Runtime, events: mpsc::Receiver<HostEvent> }

impl Drop for Bench { fn drop(&mut self) { self.host.shutdown(); } }

/// `hears` is called with every event on the host's own thread, as the application is.
fn bench(hears: impl Fn(&HostEvent) + Send + Sync + 'static) -> Option<Bench> {
    let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else {
        eprintln!("ZLC_PLUGIN_PYTHON is not set: skipping the plugin process test");
        return None;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let config = HostConfig { python: python.into(), python_path: vec![root.join("../../science/src"), root.join("tests/plugins")],
        packages: vec!["zlc_test_plugins".into()], memory_limit_mib: Some(3072) };
    let (runtime, (sender, events)) = (Runtime::new(), mpsc::channel());
    let sender = Mutex::new(sender);
    let host = PluginHost::new(config, runtime.clone(), SafeActions::new(), move |event| { hears(&event); let _ = sender.lock().unwrap().send(event); }).unwrap();
    support::install(&host).unwrap();
    host.open("doubler", "doubler", json!({}), json!({})).unwrap();
    Some(Bench { host, runtime, events })
}

fn schema() -> Arc<DatasetSchema> {
    static SCHEMA: OnceLock<Arc<DatasetSchema>> = OnceLock::new();
    SCHEMA.get_or_init(|| {
        let (one, value) = (Domain::new(vec![1], vec![], vec![]).unwrap(), Axis::new("zlc_data.scalar".into(), "value".into(), "scalar".into(),
            Coordinates::Numeric(OwnedBuffer::from_vec(vec![0_i64]).into()), None, None, None, None).unwrap());
        DatasetSchema::new(one.clone(), one, Domain::dense(vec![1], vec![value]).unwrap(), ValueSchema::new(DType::U16, Some("count".into()), None, ValidityContract::Value).unwrap()).unwrap()
    }).clone()
}

fn doubling() -> RunRequest {
    RunRequest { prepared: None, device_labels: Default::default(), device_units: Default::default(), values: json!({}), devices: Default::default(),
        shared: Default::default(), reads: Default::default(), origin: Origin::Operator, resources: json!({}), source_signal: Some(FRAMES.into()),
        run_directory: None, outputs: [("doubled".to_owned(), DOUBLED.to_owned())].into(), record_devices: false }
}

impl Bench {
    /// A run of the source, with these many shots so far.
    fn camera(&self, shots: u64) -> Generation { self.recorded(shots, json!({"count": shots})) }
    fn recorded(&self, shots: u64, record: Value) -> Generation {
        let run = self.runtime.begin("camera", vec![Declaration { signal: FRAMES.into(), schema: schema(), storage: Storage::Latest }], record).unwrap();
        for ordinal in 0..shots { self.shot(&run, ordinal); }
        run
    }
    fn shot(&self, run: &Generation, ordinal: u64) {
        let data = DataBlock::new(schema(), OwnedBuffer::from_vec(vec![ordinal as u16]).into(), Validity::Uniform(true), None).unwrap();
        self.runtime.commit(run, &Bundle { inputs: vec![Input::Event { signal: FRAMES.into(), ordinal, data, origin: None, shot_time: None }],
            metadata: json!({}), parents: vec![] }).unwrap();
    }
    fn end(&self, run: Generation) -> Generation { self.runtime.seal(&run, json!({"status": "completed"})).unwrap(); run }
    fn output(&self) -> Follower { self.runtime.follow(DOUBLED, false, ReadMode::Event, DeliveryPolicy::Follow, Start::Next).unwrap() }
    fn next(&self, timeout: Duration) -> Option<HostEvent> {
        self.events.recv_timeout(timeout).ok()
    }
    /// The order and the run of the next round.
    fn followed(&self) -> (u64, String) {
        match self.next(LONG).expect("a round") {
            HostEvent::Followed { instance, order, run, .. } => { assert_eq!(instance, "doubler"); (order, run) }
            event => panic!("instead of a round: {event:?}"),
        }
    }
    fn finished(&self, run: &str) -> (String, Value, String) {
        match self.next(LONG).expect("its end") {
            HostEvent::RunFinished { run: id, outcome, result, error, .. } => { assert_eq!(id, run); (outcome, result, error.map(|error| error.to_string()).unwrap_or_default()) }
            event => panic!("instead of the end of the round: {event:?}"),
        }
    }
    fn quiet(&self) { if let Some(event) = self.next(Duration::from_millis(700)) { panic!("nothing was to come: {event:?}"); } }
}

/// The next run of the processor's output that `output` hands over, to its end or its `count`th event:
/// the source event each was made of, and its value.
fn doubled(output: &Follower, count: usize) -> Vec<(GenerationId, u64, u32)> {
    let run = output.next(LONG).unwrap().expect("a run of its output");
    let mut events = Vec::new();
    while events.len() < count {
        match run.next(LONG) {
            Ok(Some(delivery)) => for event in delivery.publications.iter() {
                let AnyBuffer::U32(values) = event.data().unwrap().values() else { panic!("dtype") };
                let [parent] = &event.event().parents[..] else { panic!("one source event") };
                assert_eq!(event.key().ordinal, parent.key.ordinal);
                events.push((parent.key.generation, parent.key.ordinal.unwrap(), values.as_slice()[0]));
            },
            Ok(None) => panic!("its output stopped after {} events", events.len()),
            Err(RuntimeError::Sealed | RuntimeError::UnknownGeneration) => break,
            Err(error) => panic!("{error}"),
        }
    }
    events
}

fn shots(run: &Generation, count: u64) -> Vec<(GenerationId, u64, u32)> { (0..count).map(|ordinal| (run.id(), ordinal, 2 * ordinal as u32)).collect() }

/// Runs of the source that come and go while the application is busy are each evaluated from
/// their first event, in order; one that published nothing has no run of the processor.
#[test]
fn every_run_of_the_source_is_evaluated_from_its_first_event_however_busy_the_application_is() {
    // The application takes its time over the end of each run, and is not to hear of the next one before it is done.
    let (busy, early) = (AtomicBool::new(false), Arc::new(AtomicBool::new(false)));
    let overlapped = early.clone();
    let Some(bench) = bench(move |event| match event {
        HostEvent::RunFinished { .. } => { busy.store(true, Ordering::SeqCst); std::thread::sleep(Duration::from_millis(400)); busy.store(false, Ordering::SeqCst); }
        HostEvent::Followed { .. } if busy.load(Ordering::SeqCst) => overlapped.store(true, Ordering::SeqCst),
        _ => {}
    }) else { return };
    let output = bench.output();
    // The source need not exist yet.
    let order = bench.host.follow("doubler", doubling()).unwrap();
    bench.quiet();
    let first = bench.end(bench.camera(3));
    let second = bench.end(bench.camera(2));
    bench.end(bench.camera(0));
    let last = bench.camera(1);
    for (run, count) in [(&first, 3), (&second, 2)] {
        let (given, round) = bench.followed();
        assert_eq!(given, order);
        assert_eq!(bench.finished(&round), ("completed".into(), json!({"evaluated": count}), String::new()));
        assert_eq!(doubled(&output, usize::MAX), shots(run, count));
    }
    let (_, live) = bench.followed();
    assert_eq!(doubled(&output, 1), shots(&last, 1), "the run that is under way");
    assert!(!early.load(Ordering::SeqCst), "a round began before the end of the last was told");
    // It follows no longer: the round ends stopped, and the source's next run is none of its business.
    bench.host.unfollow("doubler");
    assert_eq!(bench.finished(&live).0, "stopped");
    bench.end(last);
    bench.camera(1);
    bench.quiet();
}

/// A dataset of three points, of which this many have been acquired.
fn dataset(acquired: u16) -> Snapshot {
    let point = schema();
    let axis = Axis::new("point".into(), "point".into(), "coordinate".into(), Coordinates::Index { origin: 0, len: 3 }, None, None, None, None).unwrap();
    let all = DatasetSchema::new(point.domain(DomainRole::Repeat).clone(), Domain::dense(vec![3], vec![axis]).unwrap(), point.domain(DomainRole::Cell).clone(), point.value().clone()).unwrap();
    DatasetStore::new(all).commit((0..acquired).map(|at| {
        let data = DataBlock::new(point.clone(), OwnedBuffer::from_vec(vec![at + 1]).into(), Validity::Uniform(true), None).unwrap();
        Placement::new([0, at.into()], [1, 1], data).unwrap()
    }).collect()).unwrap()
}

/// What a panel makes of a run with a set number of shots is published whole each time. A processor of that is given
/// each as it comes, and what it makes of it is such a dataset too. Of those it finds waiting it takes the newest.
#[test]
fn what_is_published_whole_each_time_is_followed_as_it_is_published() {
    let Some(bench) = bench(|_| {}) else { return };
    let output = bench.output();
    let region = || bench.runtime.begin("panel", vec![Declaration { signal: FRAMES.into(), schema: dataset(0).schema().clone(), storage: Storage::Snapshot }], json!({})).unwrap();
    let publish = |run: &Generation, acquired: u16| bench.runtime.commit(run, &Bundle { metadata: json!({}), parents: vec![],
        inputs: vec![Input::Dataset { signal: FRAMES.into(), ordinal: Some(acquired.into()), snapshot: dataset(acquired) }] }).unwrap();
    let made = |made: &Subscription, run: &Generation, acquired: u16| {
        let delivery = made.next(LONG).unwrap().expect("what was made of it");
        let [event] = &delivery.publications[..] else { panic!("one output") };
        assert_eq!((event.storage(), event.key().ordinal, event.event().parents[0].key.generation), (Storage::Snapshot, Some(acquired.into()), run.id()));
        let doubled = event.canonical().unwrap();
        let AnyBuffer::U32(values) = doubled.segments().next().unwrap().data().values() else { panic!("dtype") };
        assert_eq!(values.as_slice(), (0..3).map(|at| if at < acquired { 2 * u32::from(at + 1) } else { 0 }).collect::<Vec<_>>());
    };
    let first = region();
    publish(&first, 1);
    bench.host.follow("doubler", doubling()).unwrap();
    let (_, round) = bench.followed();
    let of_it = output.next(LONG).unwrap().unwrap();
    made(&of_it, &first, 1);
    for acquired in [2, 3] {
        publish(&first, acquired);
        made(&of_it, &first, acquired);
    }
    bench.end(first);
    assert_eq!(bench.finished(&round), ("completed".into(), json!({"evaluated": 3}), String::new()));
    bench.host.unfollow("doubler");
    let next = region();
    for acquired in [1, 2] { publish(&next, acquired); }
    let next = bench.end(next);
    let round = bench.host.start_run("doubler", doubling()).unwrap();
    made(&output.next(LONG).unwrap().unwrap(), &next, 2);
    assert_eq!(bench.finished(&round), ("completed".into(), json!({"evaluated": 1}), String::new()));
}

/// Lost with its process, it goes on once it is open again, by the same order and under its
/// name; what it could not hold of a source run that passed meanwhile fails that run alone.
#[test]
fn a_processor_lost_with_its_process_goes_on_with_what_its_source_does_next() {
    let Some(bench) = bench(|_| {}) else { return };
    bench.host.open("echo", "test.echo", json!({}), json!({})).unwrap();
    bench.host.set_node_name("doubler", "Twice the frames");
    let output = bench.output();
    let order = bench.host.follow("doubler", doubling()).unwrap();
    let first = bench.camera(1);
    let (_, round) = bench.followed();
    assert_eq!(doubled(&output, 1), shots(&first, 1));
    assert!(bench.host.spi("echo", "crash", json!([]), json!({}), Duration::from_secs(10)).is_err());
    // Each instance of the process is told lost, then the end of the run that was in one.
    let mut failed = std::collections::BTreeSet::new();
    let ended = loop {
        match bench.next(LONG).expect("the loss") {
            HostEvent::Failed { instance, .. } => { failed.insert(instance); }
            HostEvent::RunFinished { instance, run, outcome, error, .. } => break (instance, run, outcome, error.unwrap()["type"].clone()),
            event => panic!("instead of the loss: {event:?}"),
        }
    };
    assert_eq!(failed.into_iter().collect::<Vec<_>>(), ["doubler", "echo"]);
    assert_eq!(ended, ("doubler".into(), round, "failed".into(), json!("PluginLost")));
    // Far more than is kept for one that does not come: the bound is the run's, not the next one's.
    bench.end(first);
    bench.end(bench.camera(2000));
    let second = bench.camera(2);
    bench.quiet();
    bench.host.open("doubler", "doubler", json!({}), json!({})).unwrap();
    let (given, flooded) = bench.followed();
    assert_eq!(given, order);
    let (outcome, _, error) = bench.finished(&flooded);
    assert!(outcome == "failed" && error.contains("processor input"), "{outcome}: {error}");
    let (_, live) = bench.followed();
    assert_eq!(doubled(&output, 2), shots(&second, 2));
    let signal = bench.runtime.signals().into_iter().find(|item| &*item.signal == DOUBLED).unwrap();
    assert_eq!(bench.runtime.read_latest(&signal.generation, DOUBLED).unwrap().run().metadata["node_name"], "Twice the frames");
    // A close is meant: it follows no longer.
    bench.host.close("doubler").unwrap();
    assert_eq!(bench.finished(&live).0, "stopped");
    bench.host.open("doubler", "doubler", json!({}), json!({})).unwrap();
    bench.end(second);
    bench.camera(1);
    bench.quiet();
}

/// A run that fails before it has made anything of its source's leaves what the last one made standing: a board
/// of both goes on with the source alone, and has them together again from the next run on.
#[test]
fn a_run_that_fails_at_once_holds_no_picture_of_its_source_back() {
    let Some(bench) = bench(|_| {}) else { return };
    let output = bench.output();
    bench.host.follow("doubler", doubling()).unwrap();
    let mut front = Front::default();
    let mut shown = |camera: &Generation| {
        let made = bench.runtime.signals().into_iter().find(|item| &*item.signal == DOUBLED).unwrap().generation;
        bench.runtime.read_coherent_views(&[(camera.clone(), FRAMES.into(), None), (made, DOUBLED.into(), None)], &mut front).into_iter()
            .map(|read| read.unwrap().shot_roots().iter().map(|(run, _)| *run).collect::<Vec<_>>()).collect::<Vec<_>>()
    };
    let first = bench.end(bench.camera(1));
    let (_, round) = bench.followed();
    assert_eq!(bench.finished(&round).0, "completed");
    assert_eq!(shown(&first), [[first.id()], [first.id()]]);
    let broken = bench.recorded(2, json!({"broken": true}));
    let (_, round) = bench.followed();
    let (outcome, _, error) = bench.finished(&round);
    assert!(outcome == "failed" && error.contains("nothing can be made"), "{outcome}: {error}");
    assert_eq!(shown(&broken), [[broken.id()], [first.id()]]);
    bench.end(broken);
    let next = bench.camera(1);
    bench.followed();
    assert_eq!([doubled(&output, 1), doubled(&output, 1)], [shots(&first, 1), shots(&next, 1)]);
    assert_eq!(shown(&next), [[next.id()], [next.id()]]);
}

/// What it is to make is owed from its order on, and from the start of each run of its source, until that is there. A
/// source run it makes nothing of leaves what it made before standing, and that is known not to be of the last.
#[test]
fn what_it_is_to_make_is_owed_from_its_order_on() {
    use zlc_core::runtime::{Stale, Standing::{Owed, Settled}};
    let Some(bench) = bench(|_| {}) else { return };
    let standing = || (bench.runtime.standing(DOUBLED), bench.runtime.stale(DOUBLED).is_some());
    let settled = || {
        let until = Instant::now() + LONG;
        while standing().0 != Settled {
            assert!(Instant::now() < until, "nothing was made of the last");
            std::thread::sleep(Duration::from_millis(5));
        }
        let made = bench.runtime.signals().into_iter().find(|item| &*item.signal == DOUBLED).unwrap().generation;
        let last = bench.runtime.read_latest(&made, DOUBLED).unwrap();
        (last.event().parents[0].key.generation, bench.runtime.stale(DOUBLED) == Some(Stale::Unpublished(DOUBLED.into())))
    };
    let first = bench.end(bench.camera(1));
    assert_eq!(standing(), (Settled, false), "nobody has been asked for it");
    bench.host.follow("doubler", doubling()).unwrap();
    assert_eq!(standing(), (Owed, false), "of the run that stands");
    assert_eq!(settled(), (first.id(), false));
    // Its source is started again: from that on, whatever comes of it.
    let started = bench.runtime.starting([FRAMES.into()]);
    assert_eq!(standing(), (Owed, false));
    let broken = bench.recorded(2, json!({"broken": true}));
    drop(started);
    bench.end(broken);
    assert_eq!(standing().0, Owed);
    assert_eq!(settled(), (first.id(), true));
    let next = bench.end(bench.camera(1));
    assert_eq!(standing(), (Owed, true), "of a run after that one again; what stands is what it was");
    assert_eq!(settled(), (next.id(), false));
    // A run of it alone that its plugin does not take is one that came to nothing, too.
    bench.host.unfollow("doubler");
    let refused = bench.host.start_run("doubler", RunRequest { prepared: Some("gone".into()), ..doubling() }).unwrap_err();
    assert!(refused.message.contains("discarded"), "{refused}");
    assert_eq!(settled(), (next.id(), true));
    // At rest it makes nothing of what its source publishes from then on, and what it made is known to be of before.
    bench.host.follow("doubler", doubling()).unwrap();
    assert_eq!(settled(), (next.id(), false));
    bench.host.unfollow("doubler");
    bench.end(bench.camera(1));
    let left = || Some(Stale::Left { signal: DOUBLED.into(), source: FRAMES.into() });
    assert_eq!((standing(), bench.runtime.stale(DOUBLED)), ((Settled, true), left()));
    // An order that finds nothing of its source starts no run of it, that could have come to nothing.
    bench.runtime.withdraw("camera").unwrap();
    bench.host.follow("doubler", doubling()).unwrap();
    assert_eq!((standing().0, bench.runtime.stale(DOUBLED)), (Settled, Some(Stale::Sourceless { signal: DOUBLED.into(), source: FRAMES.into() })));
    bench.host.unfollow("doubler");
    bench.end(bench.recorded(0, json!({})));
    assert_eq!(bench.runtime.stale(DOUBLED), Some(Stale::Unpublished(FRAMES.into())));
    bench.host.follow("doubler", doubling()).unwrap();
    bench.host.unfollow("doubler");
    bench.end(bench.camera(1));
    assert_eq!(bench.runtime.stale(DOUBLED), left());
}

/// Another order takes the place of the one before it, whose run is stopped; a Stop that comes
/// while a run is being started is that run's; a run prepared for an order that goes is let go,
/// and one goes with the instance it was prepared in.
#[test]
fn an_order_ends_with_its_run_and_what_was_prepared_for_it() {
    let (stopping, host) = (Arc::new(AtomicBool::new(false)), Arc::new(OnceLock::<PluginHost>::new()));
    let (stops, held) = (stopping.clone(), host.clone());
    // The application stops it the moment it hears of the run, before the plugin has.
    let Some(bench) = bench(move |event| if matches!(event, HostEvent::Followed { .. }) && stops.swap(false, Ordering::SeqCst) { held.get().unwrap().unfollow("doubler"); }) else { return };
    let _ = host.set(bench.host.clone());
    let output = bench.output();
    let prepare = || bench.host.call("doubler", "query", json!({"name": "prepare_run", "values": {}, "resources": {}, "devices": {}, "source_signal": FRAMES}), LONG)
        .unwrap().value["prepared"].as_str().unwrap().to_owned();
    let source = bench.camera(1);
    let one = bench.host.follow("doubler", RunRequest { prepared: Some(prepare()), ..doubling() }).unwrap();
    let (given, round) = bench.followed();
    assert_eq!(given, one);
    assert_eq!(doubled(&output, 1), shots(&source, 1));
    let two = bench.host.follow("doubler", doubling()).unwrap();
    assert_eq!(bench.finished(&round).0, "stopped");
    let (given, round) = bench.followed();
    assert!(given == two && two != one);
    assert_eq!(doubled(&output, 1), shots(&source, 1), "from the run that stands");
    bench.host.unfollow("doubler");
    assert_eq!(bench.finished(&round).0, "stopped");
    stopping.store(true, Ordering::SeqCst);
    bench.host.follow("doubler", doubling()).unwrap();
    let (_, round) = bench.followed();
    assert_eq!(bench.finished(&round).0, "stopped");
    // Followed and let go with nothing to follow: the prepared run goes with the order.
    bench.runtime.withdraw("camera").unwrap();
    let unused = prepare();
    bench.host.follow("doubler", RunRequest { prepared: Some(unused.clone()), ..doubling() }).unwrap();
    bench.quiet();
    bench.host.unfollow("doubler");
    bench.camera(1);
    std::thread::sleep(Duration::from_secs(1));
    let gone = bench.host.start_run("doubler", RunRequest { prepared: Some(unused), ..doubling() }).unwrap_err();
    assert!(gone.message.contains("discarded"), "{gone}");
    // Its instance lost before the first round, that one is an ordinary run once it is open again.
    bench.runtime.withdraw("camera").unwrap();
    bench.host.follow("doubler", RunRequest { prepared: Some(prepare()), ..doubling() }).unwrap();
    bench.host.open("echo", "test.echo", json!({}), json!({})).unwrap();
    assert!(bench.host.spi("echo", "crash", json!([]), json!({}), Duration::from_secs(10)).is_err());
    for _ in 0..2 { let lost = bench.next(LONG); assert!(matches!(lost, Some(HostEvent::Failed { .. })), "{lost:?}"); }
    bench.host.open("doubler", "doubler", json!({}), json!({})).unwrap();
    let (output, source) = (bench.output(), bench.camera(1));
    bench.followed();
    assert_eq!(doubled(&output, 1), shots(&source, 1));
}
