//! The Rust side of the plugin protocol (docs/PLUGIN_PROTOCOL.md).
//!
//! `PluginHost` runs every plugin instance -- devices and logic nodes alike,
//! each on its own lane -- in one `python -m zlc_plugin host` process, as v2
//! ran them in one; a type that declares why it cannot share it (`isolated`)
//! gets one of its own. It routes every request between the core, devices and
//! nodes, owns the block registry, publishes node runs into the Runtime and
//! registers physical outputs for Stop all. The core holds no interpreter: an
//! instance whose call hangs is a failed instance, a process that stops
//! answering is failed instances, and each can be opened again.
#[cfg(test)]
extern crate self as zlc_plugin_host;
#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod test_application;

pub mod blocks;
mod cache;
pub mod descriptor;
mod files;
mod frame;
mod lifecycle;
mod native_input;
mod outgoing;
mod process;
pub mod services;
pub mod wire;
pub mod workers;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use zlc_core::AnyBuffer;
use zlc_core::control::{Origin, SafeActions, public_instance};
use zlc_core::dataset::DataBlock;
use zlc_core::runtime::{Bundle, Declaration, DeliveryPolicy, Follower, FollowerTicket, Generation, GenerationId, HistoryLease, Input, Read, ReadKind,
    ReadMode, RunRecord, Runtime, RuntimeError, Seen, Start, Starting, Storage, Subscription};
use zlc_core::restrict::{Indices, SelectedIndices, restricted_schema};
use zlc_core::schema::{DatasetSchema, DomainRole};
use zlc_core::store::Snapshot;

pub use blocks::{Lend, Registry};
pub use descriptor::{Catalog, CommandDescriptor, FileParam, TypeDescriptor};
use native_input::{ExactInput, Step};
use process::{Incoming, KILL_WAIT, PluginProcess};
use zlc_core::process::Job;

pub const PROTOCOL: [u32; 2] = [3, 0];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ErrorKind { Refused, Invalid, Failed, Timeout, Lost, Cancelled, StaleRun, UnknownOp, NotClaimed }

impl ErrorKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Refused => "refused", Self::Invalid => "invalid", Self::Failed => "failed", Self::Timeout => "timeout",
            Self::Lost => "lost", Self::Cancelled => "cancelled", Self::StaleRun => "stale_run", Self::UnknownOp => "unknown_op",
            Self::NotClaimed => "not_claimed",
        }
    }
    pub fn parse(text: &str) -> Self {
        match text {
            "refused" => Self::Refused, "invalid" => Self::Invalid, "timeout" => Self::Timeout, "lost" => Self::Lost,
            "cancelled" => Self::Cancelled, "stale_run" => Self::StaleRun, "unknown_op" => Self::UnknownOp,
            "not_claimed" => Self::NotClaimed, _ => Self::Failed,
        }
    }
}

/// A failed call: its kind says what is known about the device (§7).
#[derive(Clone, Debug)]
pub struct CallError {
    pub kind: ErrorKind, pub message: String, pub remote_type: String, pub traceback: String,
    /// An open refused because another client holds the device ([`DEVICE_HELD`]): the
    /// processes on this computer with the type's `sdk_modules` loaded (`zlc_core::process::Holders`).
    pub holders: Option<Value>,
    /// Each serial port that would not open while the call ran (`[{port, fault, code}]`, PLUGIN_PROTOCOL §7).
    pub serial_faults: Option<Value>,
}

/// The exception a plugin raises when the device's SDK says another client has it open.
pub const DEVICE_HELD: &str = "zlc_plugin.wire:DeviceHeld";

impl CallError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self { kind, message: message.into(), remote_type: String::new(), traceback: String::new(), holders: None, serial_faults: None }
    }
    pub fn lost(message: impl Into<String>) -> Self { Self::new(ErrorKind::Lost, message) }
    pub fn from_wire(error: &Value) -> Self {
        Self { kind: ErrorKind::parse(error["kind"].as_str().unwrap_or("failed")),
               message: error["message"].as_str().unwrap_or("").to_owned(),
               remote_type: error["type"].as_str().unwrap_or("").to_owned(),
               traceback: error["traceback"].as_str().unwrap_or("").to_owned(),
               holders: error.get("holders").cloned(), serial_faults: error.get("serial_faults").cloned() }
    }
    pub fn wire(&self) -> Value {
        let mut wire = json!({"kind": self.kind.name(), "type": self.remote_type, "message": self.message, "traceback": self.traceback});
        if let Some(holders) = &self.holders { wire["holders"] = holders.clone(); }
        if let Some(faults) = &self.serial_faults { wire["serial_faults"] = faults.clone(); }
        wire
    }
    /// The plugin raised this Python exception type (e.g. "builtins:TimeoutError").
    pub fn is(&self, remote_type: &str) -> bool { self.remote_type == remote_type }
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let kind = self.remote_type.rsplit(':').next().filter(|name| !name.is_empty()).unwrap_or(self.kind.name());
        write!(f, "{kind}: {}", self.message)
    }
}

impl From<String> for CallError { fn from(message: String) -> Self { Self::new(ErrorKind::Failed, message) } }

/// Where the interpreter is and what it imports.
pub struct HostConfig {
    pub python: PathBuf,
    /// `PYTHONPATH` of every plugin process (the science/plugin sources).
    pub python_path: Vec<PathBuf>,
    /// Packages whose `devices`/`nodes` folders are discovered.
    pub packages: Vec<String>,
    /// Memory cap of all plugin processes together, if any.
    pub memory_limit_mib: Option<u64>,
}

impl HostConfig {
    /// The interpreter [`plugin_python`] finds and the given source root.
    pub fn from_env(science_src: PathBuf) -> Result<Self, String> {
        let python = plugin_python()?;
        let memory_limit_mib = std::env::var("ZLC_PLUGIN_MEMORY_MIB").ok().and_then(|text| text.parse().ok());
        Ok(Self { python, python_path: vec![science_src], packages: vec!["zlc_atom".into()], memory_limit_mib })
    }
}

/// Why no plugin process can start on this machine.
pub const NOT_INSTALLED: &str = "The plugin Python environment is not installed: run installation.exe";

/// The interpreter plugin processes (and every other Python the core starts) run:
/// `ZLC_PLUGIN_PYTHON` (or `PYO3_PYTHON`) when set, else the answer of the one
/// resolver installation.exe's status, its install step and the GPU warmup use
/// (tools\tools_root.ps1 Get-ZlcSciencePython, asked once through
/// `install_science.ps1 -PluginPython`): the checkout's science environment
/// when one was made, else the base Python v2 runs with, as it is. The
/// executable started from Explorer needs no launcher.
pub fn plugin_python() -> Result<PathBuf, String> {
    static FOUND: std::sync::OnceLock<Result<PathBuf, String>> = std::sync::OnceLock::new();
    FOUND.get_or_init(|| {
        let named = |name: &str| std::env::var_os(name).filter(|value| !value.is_empty()).map(PathBuf::from);
        if let Some(python) = named("ZLC_PLUGIN_PYTHON").or_else(|| named("PYO3_PYTHON")) { return Ok(python); }
        use std::os::windows::process::CommandExt;
        let script = zlc_core::checkout::path("tools").join("install_science.ps1");
        let output = Command::new("powershell.exe").args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File"]).arg(&script).arg("-PluginPython")
            .stdin(Stdio::null()).creation_flags(0x0800_0000).output().map_err(|error| format!("{NOT_INSTALLED} ({}: {error})", script.display()))?; // CREATE_NO_WINDOW
        let answer = String::from_utf8_lossy(&output.stdout);
        let base = answer.lines().map(str::trim).rfind(|line| !line.is_empty()).map(PathBuf::from).filter(|path| path.is_file());
        base.ok_or_else(|| format!("{NOT_INSTALLED} ({})", answer.trim().trim_start_matches("ERROR:").trim()))
    }).clone()
}

/// What a plugin process needs in its environment beyond the interpreter, so no
/// launcher has to set it: the base installation a venv was made from (its
/// `pyvenv.cfg` `home`) first on `PATH` with its DLL folders -- for a conda base
/// the ones activation adds, as v2's launcher did, since numpy and ssl load DLLs
/// from `Library\bin`, and told to search them -- and v2's thread policy (zou_lab_control bootstrap):
/// OpenBLAS on a team of min(4, logical CPUs), Numba on OpenMP, OpenMP threads
/// that sleep when idle. An operator's own setting of each is kept.
pub fn plugin_environment(python: &std::path::Path) -> Vec<(&'static str, std::ffi::OsString)> {
    let mut environment = Vec::new();
    let home = base_home(python);
    let mut folders = vec![home.clone()];
    let conda = home.join("conda-meta").is_dir();
    if conda {
        folders.extend(["Library\\mingw-w64\\bin", "Library\\usr\\bin", "Library\\bin", "Scripts", "bin", "condabin"].map(|part| home.join(part)));
        // A conda Python (3.8+) searches PATH for an extension's DLLs only when asked to.
        if std::env::var_os("CONDA_DLL_SEARCH_MODIFICATION_ENABLE").is_none() { environment.push(("CONDA_DLL_SEARCH_MODIFICATION_ENABLE", "1".into())); }
    }
    folders.push(home.join("DLLs"));
    folders.retain(|folder| folder.is_dir());
    if !folders.is_empty() {
        if let Some(existing) = std::env::var_os("PATH") { folders.extend(std::env::split_paths(&existing)); }
        if let Ok(path) = std::env::join_paths(folders) { environment.push(("PATH", path)); }
    }
    let team = std::thread::available_parallelism().map_or(1, |count| count.get()).min(4).to_string();
    for (name, value) in [("OPENBLAS_NUM_THREADS", team.as_str()), ("NUMBA_THREADING_LAYER", "omp"), ("OMP_WAIT_POLICY", "PASSIVE")] {
        if std::env::var_os(name).is_none() { environment.push((name, value.into())); }
    }
    environment
}

/// A venv's base installation (`home` in the `pyvenv.cfg` beside `Scripts\`), else the interpreter's own folder.
fn base_home(python: &std::path::Path) -> PathBuf {
    let folder = python.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
    let configs = [folder.parent().map(|venv| venv.join("pyvenv.cfg")), Some(folder.join("pyvenv.cfg"))];
    configs.into_iter().flatten().filter_map(|config| std::fs::read_to_string(config).ok()).find_map(|text| text.lines().find_map(|line| {
        let (key, value) = line.split_once('=')?;
        (key.trim().eq_ignore_ascii_case("home") && !value.trim().is_empty()).then(|| PathBuf::from(value.trim()))
    })).unwrap_or(folder)
}

/// What the host reports to the application.
#[derive(Debug)]
pub enum HostEvent {
    /// An instance is lost: its process ended (crash, hang, protocol error), it did not answer, or its
    /// other computer is gone. The run it was in, if any, is told over after that.
    Failed { instance: String, reason: String },
    /// An instance is closed through no fault of its own: its process was ended to release another
    /// instance in it that did not answer and did not let go ([`LOST_RELEASE`]). The application
    /// opens it again, as it opened it. The run it was in, if any, is told over after that.
    Displaced { instance: String, reason: String },
    /// A processor that follows its source by `order` (what [`PluginHost::follow`] answered) goes into `run`,
    /// for a run its source began: told after the end of the one before it, and before anything else of this one.
    /// `of`: what it goes through, the whole of that run of its source.
    Followed { instance: String, order: u64, run: String, of: Seen },
    RunReady { instance: String, run: String },
    RunProgress { instance: String, run: String, message: String, current: Option<u64>, total: Option<u64> },
    /// A run is over, by its own end or lost with its instance: told once for every run that started, by what
    /// ended it (one that did not start is refused to who asked for it). `generation`: the Runtime generation
    /// it published under, if it began.
    RunFinished { instance: String, run: String, outcome: String, result: Value, error: Option<Value>, generation: Option<String> },
    /// A run asks the application: `run.operator_input`, `run.artifact`, `run.figure`, `run.animation`,
    /// `run.fit`, `run.acquire` or `core` (a catalogue command, under the run's origin). Answer with
    /// `respond(ticket, ..)`; `lent` holds the blocks the request's arrays are on.
    Request { instance: String, run: String, ticket: u64, op: String, params: Value, origin: Origin, lent: Lent },
    /// An open device told the core a fact of its own (`device.notice`, outside any
    /// request: an SLM Editor's draft solved); `lent` holds its arrays' blocks.
    Notice { instance: String, name: String, value: Value, lent: Lent },
    /// A line of a device's own log (its code's narration, `device.log`).
    DeviceLog { instance: String, line: String },
    /// An open device's instrument stopped answering (`error`, at `call`), or did not open again at the
    /// operator's Reconnect (`call` "reconnect"): nothing is asked of it until one does (`device.link`).
    Disconnected { instance: String, call: String, error: String },
    /// A device is connected again; `changed`: its settings that are not what they were.
    Reconnected { instance: String, changed: Vec<String> },
}

/// What a device's `device.link` event says of its instrument.
fn link_event(instance: String, params: &Value) -> Option<HostEvent> {
    let text = |name: &str| params[name].as_str().unwrap_or("").to_owned();
    match params["state"].as_str()? {
        "lost" => Some(HostEvent::Disconnected { instance, call: text("call"), error: text("error") }),
        "back" => Some(HostEvent::Reconnected { instance,
            changed: params["changed"].as_array().into_iter().flatten().filter_map(|text| text.as_str().map(str::to_owned)).collect() }),
        _ => None,
    }
}

/// A plugin's answer and the holds on the blocks it lent.
pub struct Reply { pub value: Value, lends: Vec<Arc<Lend>> }

impl Reply {
    /// An answer whose `$array`s are on these blocks (one hold per listing).
    pub fn new(value: Value, lends: Vec<Arc<Lend>>) -> Reply { Reply { value, lends } }
    /// Decode one `$array`/`$inline` of this reply; lent arrays are borrowed, not copied.
    pub fn array(&self, reference: &Value) -> Result<wire::Array, String> { wire::array(reference, &self.lends) }
    /// The blocks the answer lent, with multiplicity.
    pub fn lends(&self) -> &[Arc<Lend>] { &self.lends }
}

/// An instance served somewhere other than this host's plugin processes: a
/// device another core publishes (zlc-fabric). It takes the plugin protocol's
/// instance ops (`spi`, `fields`, `tune`, `values`, `command`, `make_safe`);
/// `lends` are blocks this core holds whose arrays the request carries.
pub trait Endpoint: Send + Sync {
    fn request(&self, op: &str, params: Value, lends: Vec<Arc<Lend>>, deadline: Duration) -> Result<Reply, CallError>;
    /// The instance leaves this core; the far side keeps its device.
    fn close(&self);
    /// What the endpoint has to say about its link, newest last.
    fn tail(&self, lines: usize) -> Vec<String>;
}

/// Where an instance's requests go.
#[derive(Clone)]
enum Serving { Process(Arc<PluginProcess>), Remote(Arc<dyn Endpoint>) }

impl Serving {
    fn process(&self) -> Option<&Arc<PluginProcess>> { match self { Serving::Process(process) => Some(process), Serving::Remote(_) => None } }
    /// The pid blocks are held for (0: a remote instance holds nothing here).
    fn pid(&self) -> u32 { self.process().map_or(0, |process| process.pid()) }
    /// Its process has ended: what it served is lost, and is told so once it is known how (`process_exited`).
    fn gone(&self) -> bool { self.process().is_some_and(|process| !process.alive.load(Ordering::Acquire)) }
    fn tail(&self, lines: usize) -> Vec<String> {
        match self { Serving::Process(process) => process.tail(lines), Serving::Remote(endpoint) => endpoint.tail(lines) }
    }
    /// One request; the lends' blocks become the instance's holds (a remote one sends their bytes).
    fn request(&self, registry: &Registry, op: &str, params: Value, lends: Vec<Arc<Lend>>, deadline: Duration) -> Result<Reply, CallError> {
        match self {
            Serving::Process(process) => {
                let blocks: Vec<String> = lends.iter().map(|lend| lend.name().to_owned()).collect();
                for name in &blocks { registry.hold_for(process.pid(), name)?; }
                drop(lends);
                let unread = blocks.clone();
                let incoming = process.request_with_cleanup(op, params, blocks, deadline,
                    || registry.released_by(process.pid(), &unread))?;
                Ok(Reply { value: incoming.message["ok"].clone(), lends: incoming.lends })
            }
            Serving::Remote(endpoint) => endpoint.request(op, params, lends, deadline),
        }
    }
}

/// The holds on the blocks a plugin's request lent.
#[derive(Default)]
pub struct Lent(Vec<Arc<Lend>>);

impl std::fmt::Debug for Lent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_list().entries(self.0.iter().map(|lend| lend.name())).finish()
    }
}

impl Lent {
    /// One `$array`/`$inline` of the request, borrowed from its block.
    pub fn array(&self, reference: &Value) -> Result<wire::Array, String> { wire::array(reference, &self.0) }
    /// One complete dataset of the request (`zlc_plugin.figures.dataset_to_wire`).
    pub fn dataset(&self, dataset: &Value) -> Result<wire::Dataset, String> { wire::decode_dataset(dataset, &self.0) }
}

/// What a node run is given at Start.
#[derive(Clone)]
pub struct RunRequest {
    pub prepared: Option<String>,
    pub values: Value,
    /// Device instance per requirement argument.
    pub devices: BTreeMap<String, String>,
    pub device_labels: BTreeMap<String, String>,
    /// Device instance -> the units its apparatus entry keeps (field -> spelling), told to its proxy.
    pub device_units: BTreeMap<String, BTreeMap<String, String>>,
    /// The arguments whose device the run shares (a scan's device axis); it takes every other one exclusively.
    pub shared: std::collections::BTreeSet<String>,
    /// The arguments whose device the run only reads: it takes no claim, and may call only what the device lists as reads.
    pub reads: std::collections::BTreeSet<String>,
    pub origin: Origin,
    pub resources: Value,
    /// A processor's input: the signal its deliveries come from (§5).
    pub source_signal: Option<String>,
    pub run_directory: Option<PathBuf>,
    /// Runtime signal name per output; an output not named here is `<instance>/<output>`.
    pub outputs: BTreeMap<String, String>,
    /// The application answers explicit acquisition-state requests for this run.
    pub record_devices: bool,
}

impl RunRequest {
    /// The signals it is to publish.
    fn signals(&self) -> impl Iterator<Item = Arc<str>> + '_ { self.outputs.values().map(|signal| signal.as_str().into()) }
}

#[derive(Clone)]
struct OutputState { signal: Arc<str>, schema: Arc<DatasetSchema>, storage: Storage, chunk: Option<Arc<DatasetSchema>> }

impl OutputState {
    /// The schema of the events of `entry`: the one last sent, else the one declared.
    fn event_schema(&mut self, name: &str, entry: &Value) -> Result<Arc<DatasetSchema>, String> {
        if let Some(tree) = entry.get("schema").filter(|tree| !tree.is_null()) {
            self.chunk = Some(wire::schema_from_tree(tree).map_err(|error| format!("{name}: {error}"))?);
        }
        if self.storage == Storage::Finite && self.chunk.is_none() { return Err(format!("{name}: a finite event needs its chunk schema")); }
        Ok(self.chunk.as_ref().unwrap_or(&self.schema).clone())
    }

    /// One event, as the Runtime takes it: of what is published whole each time, all of it.
    fn input(&self, name: &str, ordinal: u64, data: Arc<DataBlock>, origin: Option<[usize; 2]>, shot_time: Option<f64>) -> Result<Input, String> {
        let signal = self.signal.clone();
        if self.storage != Storage::Snapshot { return Ok(Input::Event { signal, ordinal, data, origin, shot_time }); }
        let rows = |schema: &DatasetSchema| [DomainRole::Repeat, DomainRole::Point].map(|role| schema.domain(role).size());
        if origin.is_some_and(|origin| origin != [0, 0]) || rows(data.schema()) != rows(&self.schema) {
            return Err(format!("{name}: its source publishes all of its dataset anew each time, and a part of what is made of that is not taken"));
        }
        Ok(Input::Dataset { signal, ordinal: Some(ordinal), snapshot: Snapshot::whole(data)? })
    }
}

struct RunState {
    id: String,
    origin: Origin,
    devices: BTreeMap<String, String>,
    /// The arguments of `devices` it only reads.
    reads: std::collections::BTreeSet<String>,
    signals: BTreeMap<String, String>,
    /// Until it has a generation: it was started, and is to have one.
    starting: Option<Starting>,
    generation: Option<Generation>,
    fed: Fed,
    outputs: HashMap<String, OutputState>,
    histories: Vec<HistoryLease>,
    apparatus: Option<Value>,
    stop: RunStop,
    lifecycle: lifecycle::RunLifecycle,
    resources: services::Resources,
    /// The application knows of it, so its end can be told: it asked for it, or it has been told of it
    /// ([`HostEvent::Followed`]).
    announced: bool,
}

/// A run that is over and whose end is still to be told ([`Inner::finished`]), by who ended it: nobody else has it.
#[must_use]
struct Ended { run: String, generation: Option<String> }

/// What a run takes its source's events by.
#[derive(Default)]
struct Fed {
    /// The signal its commits derive from, declared at run.begin: one run of it (a processor's),
    /// or the signal across its runs (a run that takes them itself).
    route: Option<(Arc<str>, Option<GenerationId>)>,
    /// The follower that hands over that signal's runs, and says how much of them the run has taken:
    /// a processor's, a core input's (a plugin takes from its own queue what it has yet to work on).
    follower: Option<FollowerTicket>,
    /// Each thing it is given is a whole dataset in place of the one before (`Subscription::whole`), and
    /// so is what it makes of it.
    whole: bool,
    /// An exact input consumed by a core service, never encoded for Python.
    core_input: Option<Arc<Mutex<ExactInput>>>,
}

/// What work done for a run watches: set when the run is asked to stop, and when it is gone.
struct RunStop(Arc<AtomicBool>);

impl Drop for RunStop {
    fn drop(&mut self) { self.0.store(true, Ordering::Relaxed); }
}

struct Instance {
    descriptor: Arc<TypeDescriptor>,
    serving: Serving,
    tunable: bool,
    snapshot: bool,
    /// The read-only methods the opened device implements (its open reply): what a draft query may call.
    reads: Vec<String>,
    /// What the device said of itself at its open (`device_info`; a remote one's, its publisher's open); Null when it says nothing.
    device_info: Value,
    /// The runs that claim this device, each exclusively or not (v2 DeviceClaim): two
    /// exclusive claims never hold one device; a shared one (a scan's axis) sits beside either.
    claims: Vec<(String, bool)>,
    /// Handed to another core (`lend_out`): nothing here may use it until taken
    /// back, and what it says for itself goes to that core.
    published: Option<Forward>,
    /// Why its instrument is not there, while it is not (`device.link`).
    away: Option<String>,
    local_requests: Arc<std::sync::atomic::AtomicUsize>,
    run: Option<RunState>,
    /// The runs its plugin has built already, each for an order to follow ([`PluginHost::follow`]) whose first
    /// round takes it.
    prepared: HashMap<u64, String>,
}

/// Registered under the same state lock that hands the device to the fabric,
/// covering the gap between local admission and sending the plugin request.
struct LocalRequest(Arc<std::sync::atomic::AtomicUsize>);
impl Drop for LocalRequest {
    fn drop(&mut self) { self.0.fetch_sub(1, Ordering::AcqRel); }
}

/// Where a device lent to another core says what it says for itself
/// (`device.notice`, `device.log`, `device.link`): the event's op, params and the blocks its arrays are on.
pub type Forward = Arc<dyn Fn(&str, &Value, Vec<Arc<Lend>>) + Send + Sync>;

fn published_refusal(instance: &str) -> CallError {
    CallError::new(ErrorKind::Refused, format!("{instance}: published on the bench fabric -- withdraw Remote to use it here"))
}

#[derive(Default)]
struct State {
    instances: BTreeMap<String, Instance>,
    leases: HashMap<u64, (u32, Read)>,
    next_lease: u64,
    /// Plugin requests the application has yet to answer, by ticket.
    requests: HashMap<u64, Asked>,
    next_ticket: u64,
    closed: bool,
    /// The processors that follow their source, each by the order it was last given ([`PluginHost::follow`]): that
    /// order's own thread carries it out (`rounds`) for as long as it stands here.
    orders: HashMap<String, Order>,
    /// The run an instance was last in whose end the application has not been told yet (`Inner::told`).
    untold: HashMap<String, String>,
    /// What the operator calls each node, until it is closed.
    names: HashMap<String, String>,
}

/// A processor's order to follow its source: its number, and what hands it that one's runs, which ends with it.
struct Order { number: u64, runs: Arc<Follower> }
impl Drop for Order { fn drop(&mut self) { self.runs.end(); } }

/// A plugin request the application has yet to answer: the process and request id the answer
/// goes to, and the instance that asked (a run's, or a draft query's).
struct Asked { process: Arc<PluginProcess>, id: Value, instance: String }

impl State {
    /// A number nothing else of this host has: a request's to the application, a processor's order's.
    fn ticket(&mut self) -> u64 { self.next_ticket += 1; self.next_ticket }

    /// Take the run `instance` is in out of it, its claims on devices with it. Who takes it ends it ([`Inner::end`])
    /// and tells its end.
    fn leave(&mut self, instance: &str) -> Option<RunState> {
        let run = self.instances.get_mut(instance)?.run.take()?;
        for device in run.devices.values() {
            if let Some(target) = self.instances.get_mut(device) { target.claims.retain(|(owner, _)| *owner != run.id); }
        }
        Some(run)
    }

    /// Whether `instance` still follows its source by `order`.
    fn follows(&self, instance: &str, order: u64) -> bool { self.orders.get(instance).is_some_and(|held| held.number == order) }

    /// Take the run `instance` has built already for `order`, if it is still there.
    fn take_prepared(&mut self, instance: &str, order: u64) -> Option<String> { self.instances.get_mut(instance)?.prepared.remove(&order) }
}

/// A node's dataset input: its name, and whether it takes every output of its source's producer together.
struct InputSpec { name: String, bundle: bool }

/// A dataset input's source signal, run after run, each from its first event (§5).
struct Following { runs: Arc<Follower>, standing: Option<Source>, input: Arc<InputSpec> }

impl Following {
    /// Its source's next run, the one that stood first, as soon as it has begun; None at the timeout.
    fn next(&mut self, timeout: Duration) -> Result<Option<Source>, RuntimeError> {
        if let Some(standing) = self.standing.take() { return Ok(Some(standing)); }
        Ok(self.runs.next(timeout)?.map(|run| Source { generation: run.generation(), feed: Feed::Live(run), follower: self.runs.ticket(), input: self.input.clone() }))
    }

    /// Let go of every run of what has been acquired so far, begun or still to come: the next one is of an
    /// acquisition that begins after this.
    fn skip(&mut self) -> Result<(), RuntimeError> { self.standing = None; self.runs.skip() }
}

/// One run of a dataset input's source, and the follower that handed it over.
struct Source { feed: Feed, generation: GenerationId, follower: FollowerTicket, input: Arc<InputSpec> }

/// Its events as they come, or the whole datasets of a finite run that had sealed
/// when it was asked for (v2's frozen processor evaluated the dataset as it finished).
enum Feed { Live(Subscription), Sealed(Vec<Read>) }

impl Source {
    /// How a processor's run over it is fed.
    fn fed(&self, signal: Option<&str>) -> Fed {
        Fed { route: signal.map(|signal| (Arc::from(signal), Some(self.generation))), follower: Some(self.follower),
            whole: matches!(&self.feed, Feed::Live(run) if run.whole()), core_input: None }
    }

    /// Whether it has anything to evaluate (None: not yet). A run that ended without an event has
    /// nothing; one that failed has its failure, which is its processor's to tell.
    fn begun(&self, timeout: Duration) -> Option<bool> {
        match &self.feed {
            Feed::Sealed(reads) => Some(!reads.is_empty()),
            Feed::Live(run) => match run.ready(timeout) {
                Ok(ready) => ready.then_some(true),
                Err(RuntimeError::Sealed | RuntimeError::UnknownGeneration) => Some(false),
                Err(_) => Some(true),
            },
        }
    }
}

struct Inner {
    /// Per device, the method a run last called of it and how often it has been called again since with
    /// nothing going wrong (and the slowest of those): what the journal says once instead of every time.
    repeated: Mutex<HashMap<String, (String, u64, f64)>>,
    config: HostConfig,
    /// What every plugin process gets in its environment ([`plugin_environment`]).
    environment: Vec<(&'static str, std::ffi::OsString)>,
    session: String,
    runtime: Runtime,
    safe: SafeActions,
    registry: Arc<Registry>,
    job: Job,
    /// The one discovery's answer, once it has answered (a failed one stays this host's answer).
    catalog: Mutex<Option<Result<Arc<Catalog>, String>>>,
    state: Mutex<State>,
    /// Told when what is waited for in `state` changed: by a following processor, the end of its last run
    /// told, its instance opened again, its order gone; by an instance that leaves, the run it is in told of.
    settled: Condvar,
    /// Live plugin processes by pid, apart from `state`: a lent block is released
    /// to its owner from whichever thread drops it, which may hold `state` (the
    /// runtime drops a node's previous generation inside `run.begin`). Taken
    /// after `state` when both are needed, never before it.
    processes: Mutex<HashMap<u32, Arc<PluginProcess>>>,
    /// Told from the host's own threads, which go on once it has returned: it takes the event and no more. A close
    /// asked in it would wait for the telling it is in (`forget`).
    events: Box<dyn Fn(HostEvent) + Send + Sync>,
    /// One gate per process key: finding or starting its process, and letting one that
    /// nothing uses go, are each one step, so instances opened together (Init opens them
    /// in parallel) share one process, and a closing one never ends a process another is joining.
    /// It holds the processes of its key started and not yet seen gone.
    gates: Mutex<HashMap<String, Arc<Mutex<Vec<Arc<PluginProcess>>>>>>,
    /// Where a node's device calls wait, beside the channels they arrived on.
    device_calls: workers::Workers,
    service_calls: workers::Workers,
    services: Mutex<Option<services::Handler>>,
    process_resources: Mutex<HashMap<u32, services::Resources>>,
}

/// The plugin host. Cheap to clone; clones share it.
#[derive(Clone)]
pub struct PluginHost { inner: Arc<Inner> }

const OPEN_DEADLINE: Duration = Duration::from_secs(180);
const CALL_DEADLINE: Duration = Duration::from_secs(120);
/// How long a lost instance may take to let go of what it holds -- a device's client its dead
/// server; an instance that did not answer (`unresponsive`) its overrunning call and its close --
/// before the core ends what holds it: a process ended releases every handle it had.
const LOST_RELEASE: Duration = Duration::from_secs(10);
/// How long an instance may take to close when the application ends.
const SHUTDOWN_CLOSE: Duration = Duration::from_secs(3);
/// How long Stop all waits for an output's answer. A device answers beside whatever else it does
/// (PLUGIN_PROTOCOL §4), so this only has to cover the instrument itself: the slowest takes 0.3 s
/// for a message, behind the one it is at.
const SAFE_DEADLINE: Duration = Duration::from_secs(10);
/// A retiring process is asked to exit within this, then given as long again before it is killed.
const RETIRE_ASK: Duration = Duration::from_secs(5);
/// How long a successor waits for an earlier process of its key to be gone: a retiring
/// one's two waits and its kill.
const RETIRE_WAIT: Duration = Duration::from_secs(2 * RETIRE_ASK.as_secs() + KILL_WAIT.as_secs());
/// An unanswered request this long past its deadline makes the instance unresponsive.
const OVERDUE_GRACE: Duration = Duration::from_secs(5);
/// The key of the one plugin process every type shares unless it is `isolated`.
const SHARED: &str = "plugins";

/// An instance is named as its apparatus or board names it.
fn named(instance: &str) -> Result<(), CallError> {
    if instance.is_empty() { Err(CallError::new(ErrorKind::Invalid, "An instance needs a name")) } else { Ok(()) }
}

impl PluginHost {
    pub fn new(config: HostConfig, runtime: Runtime, safe: SafeActions,
               events: impl Fn(HostEvent) + Send + Sync + 'static) -> Result<Self, String> {
        let session = uuid::Uuid::new_v4().simple().to_string()[..12].to_owned();
        let job = Job::new(config.memory_limit_mib).map_err(|error| format!("Cannot create the plugin job: {error}"))?;
        let inner = Arc::new_cyclic(|weak: &Weak<Inner>| {
            let owner = weak.clone();
            let registry = Registry::new(session.clone(), Box::new(move |pid, names| {
                if let Some(inner) = owner.upgrade() { inner.release_to(pid, names); }
            }));
            Inner { repeated: Mutex::default(), environment: plugin_environment(&config.python), config, session, runtime, safe, registry, job, catalog: Mutex::new(None),
                    state: Mutex::default(), settled: Condvar::new(), processes: Mutex::default(), events: Box::new(events), gates: Mutex::default(),
                    device_calls: workers::Workers::new("zlc-plugin-device-call"),
                    service_calls: workers::Workers::new("zlc-plugin-service"), services: Mutex::default(), process_resources: Mutex::default() }
        });
        let watched = Arc::downgrade(&inner);
        std::thread::Builder::new().name("zlc-plugin-watch".into()).spawn(move || watch(watched)).map_err(|error| error.to_string())?;
        Ok(Self { inner })
    }

    pub fn session(&self) -> &str { &self.inner.session }
    pub fn registry(&self) -> &Arc<Registry> { &self.inner.registry }

    /// Every discoverable plugin type: discovery runs once per host, and only when
    /// the catalogue kept for these sources and this environment is not current (cache.rs).
    /// Its answer, a failure too, is kept: a later call never runs it again, nor waits for
    /// anything but a discovery in progress.
    pub fn catalog(&self) -> Result<Arc<Catalog>, String> {
        let mut cached = self.inner.catalog.lock().unwrap();
        if let Some(answer) = cached.as_ref() { return answer.clone(); }
        let answer = self.discover_types().map(Arc::new);
        *cached = Some(answer.clone());
        answer
    }

    fn discover_types(&self) -> Result<Catalog, String> {
        let key = cache::key(&self.inner.config, &self.inner.environment);
        let kept = cache::read(&key).and_then(|describe| serde_json::from_slice::<Catalog>(&describe).ok());
        let catalog = match kept {
            Some(catalog) => catalog,
            None => {
                // The plugin process answers it, as it answers its instances: one interpreter,
                // one environment; a process that nothing else uses goes once it has.
                let process = self.inner.acquire(SHARED, None)?;
                let answer = process.request_untracked("describe", json!({"packages": self.inner.config.packages}), OPEN_DEADLINE);
                self.inner.done(&process);
                let describe = answer.map_err(|error| format!("Plugin discovery failed: {error}"))?.message["ok"].take();
                let catalog: Catalog = serde_json::from_value(describe.clone()).map_err(|error| format!("Plugin discovery answered: {error}"))?;
                cache::write(&key, describe.to_string().as_bytes());
                catalog
            }
        };
        if catalog.protocol[0] != PROTOCOL[0] {
            return Err(format!("Plugins speak protocol {}, the core {}", catalog.protocol[0], PROTOCOL[0]));
        }
        for error in &catalog.errors { eprintln!("{}", json!({"type": "plugin-discovery-error", "module": error.module, "error": error.error})); }
        Ok(catalog)
    }

    /// The process a type's instances open in: the one plugin process, or the type's
    /// own when it declares why it cannot share it (`isolated`).
    pub fn key_of(descriptor: &TypeDescriptor) -> String {
        if descriptor.isolated.is_empty() { SHARED.to_owned() } else { format!("type:{}", descriptor.type_id) }
    }

    /// Open one instance; `simulation` is the installation's simulation parameters, for a
    /// type standing in the simulated world.
    pub fn open(&self, instance: &str, type_id: &str, parameters: Value, simulation: Value) -> Result<Value, CallError> {
        let inner = &self.inner;
        let catalog = self.catalog()?;
        let descriptor = Arc::new(catalog.find(type_id).cloned()
            .ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("No plugin type {type_id:?}")))?);
        named(instance)?;
        {
            let state = inner.state.lock().unwrap();
            if state.closed { return Err(CallError::lost("the plugin host is closed")); }
            if state.instances.contains_key(instance) { return Err(CallError::new(ErrorKind::Refused, format!("{instance} is already open"))); }
        }
        let (began, key) = (Instant::now(), Self::key_of(&descriptor));
        let mut pid = None;
        let opened = (|| {
            // The same name still being let go in a process opens once it is, or once that process is ended.
            inner.settle_release(instance, OPEN_DEADLINE);
            let process = inner.acquire(&key, Some(instance))?;
            pid = Some(process.pid());
            let reply = match process.request("open", json!({"instance": instance, "type_id": type_id, "module": descriptor.module,
                "parameters": parameters, "simulation": simulation, "plain": true}), OPEN_DEADLINE) {
                Ok(reply) => reply,
                Err(error) => {
                    process.instances.lock().unwrap().remove(instance);
                    inner.release_process(&process);
                    return Err(error);
                }
            };
            let tunable = reply.message["ok"]["tunable"].as_bool().unwrap_or(false);
            let snapshot = reply.message["ok"]["snapshot"] == true;
            let reads = reply.message["ok"]["reads"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
            inner.admit(instance, descriptor.clone(), Serving::Process(process), tunable, snapshot, reads, reply.message["ok"]["device_info"].clone())?;
            Ok(reply.message["ok"].clone())
        })();
        // Held by another client: who on this computer has the vendor's transport loaded, looked up once, now.
        let opened = opened.map_err(|mut error| {
            if error.is(DEVICE_HELD) && !descriptor.sdk_modules.is_empty() {
                let holders = zlc_core::process::holders(&descriptor.sdk_modules);
                let named = holders.describe(&descriptor.sdk_modules.join(" / "));
                (inner.events)(HostEvent::DeviceLog { instance: instance.to_owned(), line: format!("Open refused, the device is held. {named}") });
                error.message = format!("{} -- {named}", error.message);
                error.holders = Some(holders.json());
            }
            error
        });
        // How the plugin side of a device's open went: in which process, how long, and a failure whole
        // (its Python traceback); what the device is and was opened with is the apparatus's to say.
        if descriptor.is_device() {
            zlc_core::journal::lifecycle("plugins", "device_open", json!({"instance": instance, "type_id": type_id, "process": key, "pid": pid,
                "ms": began.elapsed().as_secs_f64() * 1e3, "outcome": if opened.is_ok() { "opened" } else { "failed" },
                "error": opened.as_ref().err().map(CallError::wire)}));
        }
        opened
    }

    /// Admit a device instance served by `endpoint` (another core's published
    /// device) under `descriptor`, the type it has there: its outputs join this
    /// core's Stop all (made safe through the endpoint), its commands the catalogue; `device_info` is
    /// what it said of itself at its open there, `away` why its instrument is not there now, if it is not.
    #[allow(clippy::too_many_arguments)]
    pub fn attach(&self, instance: &str, descriptor: TypeDescriptor, endpoint: Arc<dyn Endpoint>, tunable: bool, snapshot: bool, reads: Vec<String>,
                  device_info: Value, away: Option<String>) -> Result<(), CallError> {
        if !descriptor.is_device() { return Err(CallError::new(ErrorKind::Invalid, format!("{} is not a device type", descriptor.type_id))); }
        named(instance)?;
        {
            let state = self.inner.state.lock().unwrap();
            if state.closed { return Err(CallError::lost("the plugin host is closed")); }
            if state.instances.contains_key(instance) { return Err(CallError::new(ErrorKind::Refused, format!("{instance} is already open"))); }
        }
        self.inner.admit(instance, Arc::new(descriptor), Serving::Remote(endpoint), tunable, snapshot, reads, device_info)?;
        if let Some(entry) = self.inner.state.lock().unwrap().instances.get_mut(instance) { entry.away = away; }
        Ok(())
    }

    /// The type an open instance has (a remote device's is its publisher's).
    pub fn descriptor(&self, instance: &str) -> Option<Arc<TypeDescriptor>> {
        self.inner.state.lock().unwrap().instances.get(instance).map(|entry| entry.descriptor.clone())
    }

    /// Whether an open device speaks the tunable quartet.
    pub fn tunable(&self, instance: &str) -> bool { self.inner.state.lock().unwrap().instances.get(instance).is_some_and(|entry| entry.tunable) }
    pub fn reports_settings(&self, instance: &str) -> bool { self.inner.state.lock().unwrap().instances.get(instance).is_some_and(|entry| entry.snapshot) }
    /// What an open device said of itself at its open (`device_info`); Null when it said nothing.
    pub fn device_info(&self, instance: &str) -> Value {
        self.inner.state.lock().unwrap().instances.get(instance).map_or(Value::Null, |entry| entry.device_info.clone())
    }
    pub fn reads(&self, instance: &str) -> Vec<String> {
        self.inner.state.lock().unwrap().instances.get(instance).map(|entry| entry.reads.clone()).unwrap_or_default()
    }

    /// Why an open device's instrument is not there, while it is not: what another core that takes
    /// the device now is told (`remote_event` tells it what comes after).
    pub fn away(&self, instance: &str) -> Option<String> {
        self.inner.state.lock().unwrap().instances.get(instance).and_then(|entry| entry.away.clone())
    }

    /// A device whose other computer is gone for good (zlc-fabric decides: it withdrew
    /// the device, or fell silent): whether the device is served through the fabric or is
    /// a client of that computer's own server, it leaves this core as a crashed plugin's
    /// does (v2's error state; Apply opens it again).
    pub fn lost(&self, instance: &str, reason: &str) {
        if !self.inner.state.lock().unwrap().instances.get(instance).is_some_and(|entry| entry.descriptor.is_device()) { return; }
        let _ = self.close_within(instance, LOST_RELEASE);
        (self.inner.events)(HostEvent::Failed { instance: instance.to_owned(), reason: reason.to_owned() });
    }

    // ------------------------------------------------------------ publishing (zlc-fabric)
    /// Hand an open device to another core: until `take_back`, no run, command,
    /// tune or call of this core reaches it; `serve` does, and its notices and
    /// log lines go to `forward` (they are that core's to hear).
    pub fn lend_out(&self, instance: &str, forward: Forward) -> Result<(), CallError> {
        let mut state = self.inner.state.lock().unwrap();
        let entry = state.instances.get_mut(instance).filter(|entry| entry.descriptor.is_device())
            .ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not an open device")))?;
        if matches!(entry.serving, Serving::Remote(_)) {
            return Err(CallError::new(ErrorKind::Refused, format!("{instance} already comes from the bench fabric -- publish it on the machine that owns it")));
        }
        if entry.published.is_some() { return Err(published_refusal(instance)); }
        if let Some((run, _)) = entry.claims.first() { return Err(CallError::new(ErrorKind::Refused, format!("{instance} is claimed by run {run}"))); }
        entry.published = Some(forward);
        Ok(())
    }

    /// A device another core publishes said something for itself (zlc-fabric
    /// carries its `device.notice`, `device.log` and `device.link`): told here as
    /// if it were this core's own device.
    pub fn remote_event(&self, instance: &str, op: &str, params: &Value, lends: Vec<Arc<Lend>>) {
        let remote = self.inner.state.lock().unwrap().instances.get(instance).is_some_and(|entry| matches!(entry.serving, Serving::Remote(_)));
        if !remote { return; }
        let text = |name: &str| params[name].as_str().unwrap_or("").to_owned();
        match op {
            "device.notice" => (self.inner.events)(HostEvent::Notice { instance: instance.to_owned(), name: text("name"), value: params["value"].clone(), lent: Lent(lends) }),
            "device.log" => (self.inner.events)(HostEvent::DeviceLog { instance: instance.to_owned(), line: text("line") }),
            // Attached again after a break: how its instrument stands, said when that is news here.
            "device.link" if params["state"] == "now" => match (params["away"].as_str(), self.away(instance)) {
                (Some(error), None) => self.inner.linked(instance, &json!({"state": "lost", "call": "attach", "error": error})),
                (None, Some(_)) => self.inner.linked(instance, &json!({"state": "back"})),
                _ => {}
            },
            "device.link" => self.inner.linked(instance, params),
            _ => {}
        }
    }

    pub fn take_back(&self, instance: &str) {
        if let Some(entry) = self.inner.state.lock().unwrap().instances.get_mut(instance) { entry.published = None; }
    }

    /// Actual plugin replies outstanding, including calls whose caller timed
    /// out. Fabric retirement uses this before making a device safe and reusable.
    pub fn requests_pending(&self, instance: &str) -> bool {
        self.inner.state.lock().unwrap().instances.get(instance)
            .is_some_and(|entry| entry.local_requests.load(Ordering::Acquire) > 0
                || entry.serving.process().is_some_and(|process| process.requests_pending(instance)))
    }

    /// One request of the core a device is lent to: `lends` (blocks it sent,
    /// copied into this core's own) become the device's holds.
    pub fn serve(&self, instance: &str, op: &str, mut params: Value, lends: Vec<Arc<Lend>>, deadline: Duration) -> Result<Reply, CallError> {
        let serving = {
            let state = self.inner.state.lock().unwrap();
            let entry = state.instances.get(instance).ok_or_else(|| CallError::lost(format!("{instance} is no longer open")))?;
            if entry.published.is_none() { return Err(CallError::new(ErrorKind::NotClaimed, format!("{instance} is not published"))); }
            entry.serving.clone()
        };
        params["instance"] = json!(instance);
        if op == "snapshot" {
            // A busy snapshot is unavailable metadata, never a failed device.
            // Use the same untracked request as a local Start, after the
            // fabric has checked that this connection owns the instance.
            params["plain"] = json!(true);
            let Serving::Process(process) = serving else { return Err(CallError::new(ErrorKind::Refused, "a published snapshot must come from its owning process")); };
            return process.snapshot(instance, &params["units"], deadline)
                .map(|incoming| Reply::new(incoming.message["ok"].clone(), incoming.lends));
        }
        serving.request(&self.inner.registry, op, params, lends, deadline)
    }

    /// A line in an instance's log (what the bench fabric did with it).
    pub fn note(&self, instance: &str, line: &str) {
        let serving = self.inner.state.lock().unwrap().instances.get(instance).map(|entry| entry.serving.clone());
        if let Some(Serving::Process(process)) = serving { process.note(line); }
    }

    /// A device type's hardware scan (v2 Scan hardware), with no instance opened:
    /// in the process its instances open in (a vendor runtime that is a process
    /// singleton is the one its open devices use), answering `{found, notes}` or
    /// the scan's refusal. `excluded`: the resources bound now, which it touches none of.
    pub fn discover(&self, type_id: &str, excluded: &[String], deadline: Duration) -> Result<Value, CallError> {
        self.typed(type_id, "discover", json!({"excluded": excluded}), deadline)
    }

    /// What a row leaves blank, found before it opens (`resolve`), with no instance opened, in
    /// the process its instance will open in: `{parameters, note}` or why it found nothing.
    pub fn resolve(&self, type_id: &str, parameters: Value, excluded: &[String], deadline: Duration) -> Result<Value, CallError> {
        self.typed(type_id, "resolve", json!({"parameters": parameters, "excluded": excluded}), deadline)
    }

    /// One op of a type rather than of an instance (`discover`, `resolve`), on its process's own thread.
    fn typed(&self, type_id: &str, op: &str, mut params: Value, deadline: Duration) -> Result<Value, CallError> {
        let inner = &self.inner;
        let catalog = self.catalog()?;
        let descriptor = catalog.find(type_id).ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("No plugin type {type_id:?}")))?;
        if inner.state.lock().unwrap().closed { return Err(CallError::lost("the plugin host is closed")); }
        let process = inner.acquire(&Self::key_of(descriptor), None)?;
        for (key, value) in [("type_id", json!(type_id)), ("module", json!(descriptor.module)), ("plain", json!(true))] { params[key] = value; }
        let answer = process.request_untracked(op, params, deadline);
        inner.done(&process);
        answer.map(|reply| reply.message["ok"].clone())
    }

    /// Close one instance; a process it leaves with nothing to serve ends.
    pub fn close(&self, instance: &str) -> Result<(), CallError> { self.close_within(instance, CALL_DEADLINE) }

    fn close_within(&self, instance: &str, deadline: Duration) -> Result<(), CallError> {
        let inner = &self.inner;
        // A close is its instance's Stop: it follows nothing any more, and the run it is in is stopped as
        // Stop stops it (it ends stopped, and what it waits for in the core ends).
        let _ = self.redirect(instance, None);
        let serving = {
            let mut state = inner.state.lock().unwrap();
            state.names.remove(instance);
            state.instances.get(instance).map(|entry| (entry.serving.clone(), entry.descriptor.clone()))
        };
        let Some((serving, descriptor)) = serving else {
            // A node whose process was lost is closed all the same: what its finished runs published goes with it.
            if instance.starts_with(zlc_core::control::NODE_INSTANCE) { let _ = inner.runtime.withdraw(public_instance(instance)); }
            // One taken out of its process as unresponsive is answered once that process has let it
            // go, or has been ended, which lets go of everything it held: never refused while it is.
            inner.settle_release(instance, deadline);
            // Init can fail after acquiring a handle but before admission. Its
            // SDK lane owns that cleanup even though no live host entry exists.
            let processes: Vec<_> = inner.processes.lock().unwrap().values()
                .filter(|process| process.alive.load(Ordering::Acquire) && !process.retiring.load(Ordering::Acquire) && !process.ending()).cloned().collect();
            for process in processes { process.request("close", json!({"instance": instance}), deadline)?; }
            return Ok(());
        };
        // Said for a device: where it was served, how long its close took, and a failure whole.
        let (began, pid) = (Instant::now(), serving.pid());
        let closed = self.close_admitted(instance, serving, &descriptor, deadline);
        if descriptor.is_device() {
            zlc_core::journal::lifecycle("plugins", "device_close", json!({"instance": instance, "type_id": descriptor.type_id, "pid": (pid != 0).then_some(pid),
                "ms": began.elapsed().as_secs_f64() * 1e3, "outcome": if closed.is_ok() { "closed" } else { "failed" },
                "error": closed.as_ref().err().map(CallError::wire)}));
        }
        closed
    }

    /// Close an admitted instance served by `serving`.
    fn close_admitted(&self, instance: &str, serving: Serving, descriptor: &Arc<TypeDescriptor>, deadline: Duration) -> Result<(), CallError> {
        let (inner, why) = (&self.inner, "the instance closed");
        let process = match serving {
            Serving::Process(process) => process,
            // Another core's device: no run is in it.
            Serving::Remote(endpoint) => { let _ = inner.forget(instance, 0, why, None); endpoint.close(); return Ok(()); }
        };
        self.refuse_waits(instance);
        // A refused/failed close still owns its handle. Keep the host entry so
        // another Init cannot open over it; a later Close retries that owner.
        process.request("close", json!({"instance": instance}), deadline)?;
        // Its plugin ends the run it is in before it answers; one it left behind is over with it.
        if let Some(run) = inner.forget(instance, process.pid(), why, None) { inner.run_lost(instance, run, why); }
        // A node closed (removed, or its layout replaced) takes its signals with it (v2 retire).
        if !descriptor.is_device() { let _ = inner.runtime.withdraw(public_instance(instance)); }
        process.instances.lock().unwrap().remove(instance);
        inner.release_process(&process);
        Ok(())
    }

    /// What a closing instance waits for the application to answer is refused now -- the application
    /// closing it may be the very one that would have answered, busy closing it (its window's turn
    /// closes its plugins).
    fn refuse_waits(&self, instance: &str) {
        let asked: Vec<Asked> = {
            let mut state = self.inner.state.lock().unwrap();
            let tickets: Vec<u64> = state.requests.iter().filter(|(_, asked)| asked.instance == instance).map(|(ticket, _)| *ticket).collect();
            tickets.into_iter().filter_map(|ticket| state.requests.remove(&ticket)).collect()
        };
        for asked in asked {
            self.inner.answer(&asked.process, &asked.id, Err(CallError::new(ErrorKind::Cancelled, format!("{instance} is closing"))));
        }
    }

    /// Refused while a run claims `instance` (when `unclaimed` is asked) or another core holds it.
    fn admit_local(&self, instance: &str, unclaimed: bool) -> Result<LocalRequest, CallError> { self.admit_if(instance, unclaimed, |entry| entry.published.is_none()) }

    /// The operator's Reconnect of a device no run here holds. One another core holds is that core's to
    /// use, but not while its instrument is gone: nobody can then, and its cable is on this computer.
    fn admit_reconnect(&self, instance: &str) -> Result<LocalRequest, CallError> {
        self.admit_if(instance, true, |entry| entry.published.is_none() || entry.away.is_some())
    }

    fn admit_if(&self, instance: &str, unclaimed: bool, ours: impl Fn(&Instance) -> bool) -> Result<LocalRequest, CallError> {
        let state = self.inner.state.lock().unwrap();
        let entry = state.instances.get(instance).ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not open")))?;
        if !ours(entry) { return Err(published_refusal(instance)); }
        if unclaimed { if let Some((run, _)) = entry.claims.first() { return Err(CallError::new(ErrorKind::NotClaimed, format!("{instance} is claimed by run {run}"))); } }
        entry.local_requests.fetch_add(1, Ordering::AcqRel);
        Ok(LocalRequest(entry.local_requests.clone()))
    }

    /// Call the open device's adapter (the core's own use: plain JSON reply).
    pub fn spi(&self, instance: &str, method: &str, args: Value, kwargs: Value, deadline: Duration) -> Result<Reply, CallError> {
        let _request = self.admit_local(instance, true)?;
        self.inner.call(instance, "spi", json!({"method": method, "args": args, "kwargs": kwargs}), deadline)
    }

    /// Any instance operation (`fields`, `tune`, `values`, `command`, `query`, `configure`, `reconnect`).
    pub fn call(&self, instance: &str, op: &str, params: Value, deadline: Duration) -> Result<Reply, CallError> {
        let _request = if op == "reconnect" { self.admit_reconnect(instance)? } else { self.admit_local(instance, false)? };
        // What the core asks of a plugin instance: the operation and, for a device method, which.
        let (began, method) = (Instant::now(), params.get("method").and_then(Value::as_str).map(str::to_owned));
        let answer = self.inner.call(instance, op, params, deadline);
        // A question a draft or the bench asks changes nothing: said only when it fails.
        if answer.is_err() || !matches!(op, "query" | "snapshot" | "values" | "fields") {
            zlc_core::journal::note_with("plugins", "call", || json!({"instance": instance, "op": op, "method": method,
                "ms": began.elapsed().as_secs_f64() * 1e3, "error": answer.as_ref().err().map(|error| error.message.clone())}));
        }
        answer
    }

    /// The bench at a Start (`snapshot`, §5): an open device's settings as plain JSON, null when it
    /// does not report them; a field `units` names is recorded in that unit (field -> spelling). A device busy in another run's call may miss `deadline`, which says
    /// nothing of its health (untracked: the late answer is dropped). A remote
    /// device uses its owner's identical snapshot operation over the fabric.
    pub fn snapshot(&self, instance: &str, units: &Value, deadline: Duration) -> Result<Value, CallError> {
        let _request = self.admit_local(instance, false)?;
        let serving = {
            let state = self.inner.state.lock().unwrap();
            let entry = state.instances.get(instance).filter(|entry| entry.descriptor.is_device())
                .ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not an open device")))?;
            if entry.published.is_some() { return Err(published_refusal(instance)); }
            entry.serving.clone()
        };
        let params = json!({"instance": instance, "plain": true, "units": units});
        match serving {
            Serving::Process(process) => process.snapshot(instance, units, deadline).map(|reply| reply.message["ok"].clone()),
            Serving::Remote(endpoint) => endpoint.request("snapshot", params, Vec::new(), deadline).map(|reply| reply.value),
        }
    }

    /// A processor follows `request.source_signal` from now on: for every run of it that publishes, the
    /// one that stands now first, the host starts one of `instance` ([`HostEvent::Followed`], with the
    /// number answered here), which reads its source's from the first event however late it comes to it.
    /// One that fails ends alone. An instance lost with its process goes on once it is open again. This
    /// lasts until `unfollow`, another `follow` or its close; the run it is in now is asked to stop. A run
    /// prepared for it is the first one's. Waits for no plugin.
    pub fn follow(&self, instance: &str, mut request: RunRequest) -> Result<u64, CallError> {
        let inner = &self.inner;
        let descriptor = inner.node_type(instance)?;
        if !descriptor.is_processor() { return Err(CallError::new(ErrorKind::Invalid, format!("{instance} is not a processor, which alone follows a source"))); }
        let following = inner.follow_source(descriptor.active_input(&request.values), request.source_signal.as_deref(), Start::Replay)?;
        following.runs.makes(request.signals());
        // One of the run that stands is started with the order, where that has anything.
        let starting = following.standing.as_ref().is_some_and(|source| source.begun(Duration::ZERO) == Some(true)).then(|| self.starting(&request));
        let order = inner.state.lock().unwrap().ticket();
        self.redirect(instance, Some((Order { number: order, runs: following.runs.clone() }, request.prepared.take())))?;
        let (weak, name) = (Arc::downgrade(inner), instance.to_owned());
        let spawned = std::thread::Builder::new().name(format!("zlc-follow-{instance}")).spawn(move || rounds(&weak, &name, order, request, following, starting));
        if let Err(error) = spawned { self.unfollow(instance); return Err(CallError::from(error.to_string())); }
        Ok(order)
    }

    /// It no longer follows: the run it is in is asked to stop, none begins after it, and none is owed.
    pub fn unfollow(&self, instance: &str) { let _ = self.redirect(instance, None); }

    /// Give `instance` this order in place of the one it had, with the run it has built already for it, and ask
    /// the run it is in to stop, in one step: no run of the old order begins after it. Told without waiting for
    /// the plugin's channel.
    fn redirect(&self, instance: &str, order: Option<(Order, Option<String>)>) -> Result<(), CallError> {
        let (gone, stopping) = {
            let mut state = self.inner.state.lock().unwrap();
            let gone = match order {
                Some(_) if state.closed => return Err(CallError::lost("the plugin host is closed")),
                Some((order, prepared)) => {
                    if let (Some(run), Some(entry)) = (prepared, state.instances.get_mut(instance)) { entry.prepared.insert(order.number, run); }
                    state.orders.insert(instance.to_owned(), order)
                }
                None => state.orders.remove(instance),
            };
            (gone, state.instances.get_mut(instance).and_then(|entry| {
                let (process, run) = (entry.serving.process()?.clone(), entry.run.as_mut()?);
                run.ask_stop().then(|| (process, run.id.clone()))
            }))
        };
        drop(gone);
        self.inner.settled.notify_all();
        if let Some((process, run)) = stopping { process.post(&stop_event(instance, &run), |_| {}); }
        Ok(())
    }

    /// The current operator name; run.begin freezes it into that run's record.
    pub fn set_node_name(&self, instance: &str, name: &str) { self.inner.state.lock().unwrap().names.insert(instance.to_owned(), name.to_owned()); }

    /// A run of this request is started: from now on what stands of its signals is of the run before
    /// (`Runtime::starting`). To be held until `start_run`, which says so itself, has returned.
    pub fn starting(&self, request: &RunRequest) -> Starting { self.inner.runtime.starting(request.signals()) }

    /// Start one run of a node instance, claiming its devices; returns the run id.
    pub fn start_run(&self, instance: &str, request: RunRequest) -> Result<String, CallError> {
        let inner = &self.inner;
        let starting = self.starting(&request);
        let descriptor = inner.node_type(instance)?;
        let input = descriptor.active_input(&request.values);
        let signal = request.source_signal.as_deref();
        let core = input.is_some_and(|input| input["consumer"] == "core");
        if core && (descriptor.is_processor() || input.is_some_and(|input| input["delivery"] != "exact" || input["select_bundle"] == true)) {
            return Err(CallError::new(ErrorKind::Invalid, "a core input requires one exact non-processor input"));
        }
        // Its input is subscribed before it starts: nothing published in between is lost. A processor
        // evaluates the one run that stands: a live finite one from the first event it committed (v2), a
        // sealed one as its whole dataset. Another node started on a source signal over an exact input (a
        // scan that fires the pulse driving that source) takes that signal's runs itself, the one
        // publishing now, if any, then each that begins while it runs (the acquisition it restarts);
        // over a 'latest' input it reads its source by name (v2: no source route).
        let (mut source, mut exact, mut fed) = (None, None, Fed::default());
        if descriptor.is_processor() {
            let standing = inner.follow_source(input, signal, Start::Replay)?.standing
                .ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{} is not a Runtime signal", signal.unwrap_or_default())))?;
            fed = standing.fed(signal);
            source = Some(standing);
        } else if let Some(signal) = signal.filter(|_| input.is_some_and(|input| input["delivery"] == "exact")) {
            let taken = ExactInput::new(inner.follow_source(input, Some(signal), Start::Current)?);
            fed.route = Some((signal.into(), None));
            if core { fed.follower = Some(taken.ticket()); fed.core_input = Some(Arc::new(Mutex::new(taken))); } else { exact = Some(taken); }
        }
        let run = uuid::Uuid::new_v4().to_string();
        let (process, devices) = Inner::enter(&mut inner.state.lock().unwrap(), instance, &run, &request, starting, fed, true)?;
        if let Err(error) = inner.start(instance, &run, &process, devices, &request) {
            // The refusal says its end.
            if let Some(ended) = inner.end_run(instance, &run, "failed", &json!({"error": error.message})) { inner.told(instance, &ended.run); }
            return Err(error);
        }
        let (weak, name, id) = (Arc::downgrade(inner), instance.to_owned(), run.clone());
        let feeder = std::thread::Builder::new().name(format!("zlc-input-{instance}"));
        let fed = match (source, exact) {
            (Some(source), _) => feeder.spawn(move || deliver(&weak, &name, &id, &process, source)).map(|_| ()),
            (_, Some(input)) => feeder.spawn(move || feed(&weak, &name, &id, &process, input)).map(|_| ()),
            _ => Ok(()),
        };
        // It started, and nothing hands it its source: it is stopped, which ends it.
        if let Err(error) = fed { let _ = self.stop_run(instance, &run); return Err(CallError::from(error.to_string())); }
        Ok(run)
    }

    /// Let go of a run `instance` has built already (`prepare_run`) and that is not to start.
    pub fn discard(&self, instance: &str, prepared: String) { self.inner.discard(instance, Some(prepared)); }

    /// Answer a plugin's `HostEvent::Request` (operator input, artifact, acquisition, core command).
    /// The answer is queued for the plugin's writer and never waited for (the window's turn answers).
    pub fn respond(&self, ticket: u64, result: Result<Value, CallError>) {
        let waiting = self.inner.state.lock().unwrap().requests.remove(&ticket);
        if let Some(asked) = waiting { self.inner.answer(&asked.process, &asked.id, result.map(|value| (value, Vec::new()))); }
    }

    /// Answer what a run asked for to go on with (its acquisition, its devices' state, a play): that, or why it gets none
    /// ([`RunState::refusal`]).
    pub fn grant(&self, ticket: u64, result: Result<Value, String>) {
        let result = result.map_err(|error| {
            let state = self.inner.state.lock().unwrap();
            let run = state.requests.get(&ticket).and_then(|asked| state.instances.get(&asked.instance)?.run.as_ref());
            match run { Some(run) => run.refusal(error), None => CallError::new(ErrorKind::Refused, error) }
        });
        self.respond(ticket, result);
    }

    /// Freeze the application's configured device state before this run publishes.
    pub fn record_devices(&self, instance: &str, run: &str, apparatus: Value) -> Result<(), CallError> {
        let mut state = self.inner.state.lock().unwrap();
        let current = Inner::run_of(&mut state, &json!({"instance": instance, "run": run}))?;
        if current.generation.is_some() { return Err(CallError::new(ErrorKind::Refused, "device state must be recorded before the first publication")); }
        current.apparatus = Some(apparatus);
        Ok(())
    }

    /// Ask a run to stop; it ends with `RunFinished`. Told without waiting for the plugin's channel.
    pub fn stop_run(&self, instance: &str, run: &str) -> Result<(), CallError> {
        let process = {
            let mut state = self.inner.state.lock().unwrap();
            let entry = state.instances.get_mut(instance).ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not open")))?;
            let Some(current) = entry.run.as_mut().filter(|current| current.id == run) else {
                return Err(CallError::new(ErrorKind::StaleRun, format!("{run} is not {instance}'s current run")));
            };
            let process = entry.serving.process().cloned().ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not a node of this core")))?;
            if !current.ask_stop() { return Ok(()); }
            process
        };
        process.post(&stop_event(instance, run), |_| {});
        Ok(())
    }

    /// What work done for this run watches: set once it is asked to stop or is gone
    /// (already set when it is not the instance's current run).
    pub fn run_stop(&self, instance: &str, run: &str) -> Arc<AtomicBool> {
        let state = self.inner.state.lock().unwrap();
        let current = state.instances.get(instance).and_then(|entry| entry.run.as_ref()).filter(|current| current.id == run);
        current.map_or_else(|| Arc::new(AtomicBool::new(true)), |current| current.stop.0.clone())
    }

    /// Whether `instance` is in `run`: false from before that run's end is told ([`HostEvent::RunFinished`]).
    pub fn running(&self, instance: &str, run: &str) -> bool { self.inner.current_run(instance, run) }

    /// Tell a run what a core read it watches now says (`ctx.watch`): `watch` names the watch,
    /// `answer` is the read's new answer, or why there is none ([`RunState::refusal`]). Refused (StaleRun) once the run
    /// has ended, so the teller stops.
    pub fn tell_watch(&self, run: &str, watch: &str, answer: Result<Value, String>) -> Result<(), CallError> {
        let (instance, process, told) = {
            let state = self.inner.state.lock().unwrap();
            let (instance, entry, current) = state.instances.iter()
                .find_map(|(name, entry)| Some((name, entry, entry.run.as_ref().filter(|current| current.id == run)?)))
                .ok_or_else(|| CallError::new(ErrorKind::StaleRun, format!("{run} has ended")))?;
            let process = entry.serving.process().cloned().ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not a node of this core")))?;
            let told = match answer { Ok(value) => json!({"value": value}), Err(error) => json!({"error": current.refusal(error).wire()}) };
            (instance.clone(), process, told)
        };
        process.event("run.watched", json!({"instance": instance, "run": run, "watch": watch, "told": told}))
    }

    /// Open instances: (id, type, pid; 0 for one another core serves).
    pub fn instances(&self) -> Vec<(String, String, u32)> {
        let state = self.inner.state.lock().unwrap();
        state.instances.iter().map(|(name, entry)| (name.clone(), entry.descriptor.type_id.clone(), entry.serving.pid())).collect()
    }

    /// The last lines a plugin's process wrote to its log (a remote device: its link's).
    pub fn log(&self, instance: &str, lines: usize) -> Vec<String> {
        let state = self.inner.state.lock().unwrap();
        state.instances.get(instance).map(|entry| entry.serving.tail(lines)).unwrap_or_default()
    }

    /// Close everything and end every plugin process.
    pub fn shutdown(&self) {
        // Nodes close before the devices they use: a run ends what it began on a device (a capture,
        // a playback) while that device is still open, so the device closes idle, after it.
        let (devices, nodes): (Vec<_>, Vec<_>) = {
            let mut state = self.inner.state.lock().unwrap();
            state.closed = true;
            state.orders.clear();
            state.instances.iter().map(|(name, entry)| (name.clone(), entry.descriptor.is_device())).partition(|(_, device)| *device)
        };
        // Shutdown alone may end the owner. A full pipe can hold even close/exit
        // behind a frame already being written, so the existing close + exit
        // budget (the nodes' closes, the devices', the exits) needs an independent
        // timer that does not acquire the writer.
        let owned: Vec<_> = self.inner.processes.lock().unwrap().values().cloned().collect();
        let closing = self.inner.clone();
        let (finished, finish) = std::sync::mpsc::channel::<()>();
        let watchdog = std::thread::spawn(move || {
            if matches!(finish.recv_timeout(SHUTDOWN_CLOSE + Duration::from_secs(10)), Err(std::sync::mpsc::RecvTimeoutError::Timeout)) {
                let left: Vec<_> = owned.iter().filter(|process| !process.wait_exit(Duration::ZERO)).collect();
                for process in &left { process.retiring.store(true, Ordering::Release); }
                let terminated = closing.job.terminate();
                let how = match &terminated {
                    Ok(()) => "terminated with the plugin job: shutdown overran its bound".to_owned(),
                    Err(error) => format!("killed: shutdown overran its bound and the plugin job could not be terminated ({error})"),
                };
                for process in &left { process.ended_as(&how); }
                zlc_core::journal::lifecycle("plugins", "shutdown_overran", json!({"pids": left.iter().map(|process| process.pid()).collect::<Vec<_>>(),
                    "keys": left.iter().map(|process| process.key.clone()).collect::<Vec<_>>(), "bound_s": (SHUTDOWN_CLOSE + Duration::from_secs(10)).as_secs_f64(),
                    "job_terminated": terminated.is_ok(), "error": terminated.as_ref().err().map(ToString::to_string)}));
                if terminated.is_err() { for process in left { process.kill(&how); } }
            }
        });
        // Every node closes at once and within a bound, then every device: a run that does not stop
        // (a scan waiting for an input that will not come) cannot hold the application open.
        for names in [nodes, devices] {
            let closers: Vec<_> = names.into_iter().map(|(name, device)| { let host = self.clone();
                std::thread::spawn(move || {
                    let (began, pid) = (Instant::now(), host.instances().into_iter().find(|(open, _, _)| *open == name).map(|(_, _, pid)| pid));
                    // A device's close is said by `close_within` (device_close); a node's failed close is said here.
                    if let Err(error) = host.close_within(&name, SHUTDOWN_CLOSE) {
                        if !device {
                            zlc_core::journal::lifecycle("plugins", "node_close", json!({"instance": name, "pid": pid.filter(|pid| *pid != 0),
                                "ms": began.elapsed().as_secs_f64() * 1e3, "outcome": "failed", "at": "shutdown", "error": error.wire()}));
                        }
                    }
                }) }).collect();
            for closer in closers { let _ = closer.join(); }
        }
        let processes: Vec<_> = self.inner.processes.lock().unwrap().drain().map(|(_, process)| process).collect();
        let retirers: Vec<_> = processes.into_iter().map(|process| { let inner = self.inner.clone();
            std::thread::spawn(move || inner.retire(&process)) }).collect();
        for retirer in retirers { let _ = retirer.join(); }
        let _ = finished.send(());
        let _ = watchdog.join();
    }
}

impl Inner {
    fn gate(&self, key: &str) -> Arc<Mutex<Vec<Arc<PluginProcess>>>> { self.gates.lock().unwrap().entry(key.to_owned()).or_default().clone() }

    /// The live process of `key`, started if there is none, now in use by `instance`
    /// (or by a request that is no instance's, until [`Inner::done`]).
    fn acquire(self: &Arc<Self>, key: &str, instance: Option<&str>) -> Result<Arc<PluginProcess>, String> {
        let gate = self.gate(key);
        let mut started = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let process = match self.live(key) {
            Some(process) => process,
            None => {
                // An earlier process of this key still ending may hold hardware its successor is
                // about to open (a Basler is exclusive to one process): the new one starts once
                // every earlier one is gone -- its interpreter, not only its launcher. `retire`
                // ends one within RETIRE_WAIT, killing it if it must.
                for earlier in started.iter() {
                    if !earlier.wait_exit(RETIRE_WAIT) {
                        let reason = format!("the earlier plugin process {} (pid {}) of {key} has not ended {:.0} s after it was {}; a device it holds could not be opened by its successor",
                            earlier.key, earlier.pid(), RETIRE_WAIT.as_secs_f64(), earlier.ended_by().map_or("told to".to_owned(), |how| format!("ended ({how})")));
                        zlc_core::journal::lifecycle("plugins", "process_not_gone", json!({"key": key, "pid": earlier.pid(), "waited_s": RETIRE_WAIT.as_secs_f64(),
                            "ended_by": earlier.ended_by()}));
                        return Err(reason);
                    }
                }
                started.clear();
                self.spawn(key, &mut started)?
            }
        };
        match instance {
            Some(instance) => { process.instances.lock().unwrap().insert(instance.to_owned()); }
            None => { process.users.fetch_add(1, Ordering::AcqRel); }
        }
        Ok(process)
    }

    /// A request that was no instance's has been answered.
    fn done(&self, process: &Arc<PluginProcess>) {
        process.users.fetch_sub(1, Ordering::AcqRel);
        self.release_process(process);
    }

    /// A live process of `key` the core is not ending.
    fn live(&self, key: &str) -> Option<Arc<PluginProcess>> {
        self.processes.lock().unwrap().values()
            .find(|process| process.key == key && process.alive.load(Ordering::Acquire) && !process.retiring.load(Ordering::Acquire) && !process.ending()).cloned()
    }

    fn command(&self) -> Command {
        let mut command = Command::new(&self.config.python);
        let mut paths = self.config.python_path.clone();
        if let Some(existing) = std::env::var_os("PYTHONPATH") { paths.extend(std::env::split_paths(&existing)); }
        command.env_remove("PYTHONHOME").env("PYTHONUNBUFFERED", "1").env("PYTHONIOENCODING", "utf-8")
            .env("PYTHONPATH", std::env::join_paths(paths).unwrap_or_default());
        // The plugins' caches (startup solves, SLM GPU choices, CuPy's compiled kernels) stay in
        // the checkout's runtime folder, as everything a running program writes.
        command.env("ZLC_V3_LOCAL", zlc_core::checkout::local_root());
        if std::env::var_os("CUPY_CACHE_DIR").is_none() { command.env("CUPY_CACHE_DIR", zlc_core::checkout::local("cupy")); }
        // The base installation's DLL folders and v2's thread policy (past four, OpenBLAS
        // threads on a solver's matrices wait on each other): the plugin processes do the
        // science (WGS solves, fits).
        command.envs(self.environment.iter().map(|(name, value)| (name, value)));
        command
    }

    /// Start a plugin process of `key`, joining `started` (its gate's) the moment it
    /// exists; its start, or why it did not, is the session's.
    fn spawn(self: &Arc<Self>, key: &str, started: &mut Vec<Arc<PluginProcess>>) -> Result<Arc<PluginProcess>, String> {
        let began = Instant::now();
        let started = self.start_process(key, started);
        let ms = began.elapsed().as_secs_f64() * 1e3;
        match &started {
            Ok(process) => zlc_core::journal::lifecycle("plugins", "process_started", json!({"key": key, "pid": process.pid(), "ms": ms,
                "python": self.config.python})),
            Err(error) => zlc_core::journal::lifecycle("plugins", "process_not_started", json!({"key": key, "ms": ms, "python": self.config.python, "error": error})),
        }
        started
    }

    fn start_process(self: &Arc<Self>, key: &str, started: &mut Vec<Arc<PluginProcess>>) -> Result<Arc<PluginProcess>, String> {
        // In the job before its first instruction: the venv launcher's interpreter is born in it.
        let child = self.job.spawn(self.command().args(["-m", "zlc_plugin", "host"]).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()),
            windows_sys::Win32::System::Threading::CREATE_NO_WINDOW)
            .map_err(|error| format!("Cannot start a plugin process with {}: {error}", self.config.python.display()))?;
        let (process, stdout, stderr) = PluginProcess::new(key.to_owned(), child);
        started.push(process.clone());
        let label = key.to_owned();
        process.read_log(stderr, move |us, line| eprintln!("[{}] [plugin {label}] {line}", zlc_core::process::local_time(us)));
        let (weak, reading) = (Arc::downgrade(self), process.clone());
        std::thread::Builder::new().name(format!("zlc-plugin-read-{key}"))
            .spawn(move || read_loop(weak, reading, stdout)).map_err(|error| error.to_string())?;
        let hello = match process.request("hello", json!({"protocol": PROTOCOL, "session": self.session}), OPEN_DEADLINE) {
            Ok(hello) => hello,
            Err(error) => { process.kill("killed: its handshake failed"); return Err(format!("Plugin process handshake: {error}; {}", process.tail(8).join(" | "))); }
        };
        if hello.message["ok"]["protocol"][0].as_u64() != Some(u64::from(PROTOCOL[0])) {
            self.retire(&process);
            return Err(format!("Plugin process speaks protocol {}", hello.message["ok"]["protocol"]));
        }
        // A venv's python.exe is a launcher: the interpreter, which names and owns the
        // blocks and opens the devices, is its child, and reports its own pid.
        let named = hello.message["ok"]["pid"].as_u64().and_then(|pid| u32::try_from(pid).ok()).ok_or_else(|| "Plugin process handshake has no pid".to_owned())
            .and_then(|pid| process.adopt_interpreter(pid, &self.job).map(|()| pid));
        let pid = match named {
            Ok(pid) => pid,
            Err(error) => { process.kill("killed: its handshake named no interpreter of its own"); return Err(error); }
        };
        self.processes.lock().unwrap().insert(pid, process.clone());
        Ok(process)
    }

    fn call(&self, instance: &str, op: &str, mut params: Value, deadline: Duration) -> Result<Reply, CallError> {
        let (serving, file) = {
            let state = self.state.lock().unwrap();
            let entry = state.instances.get(instance).ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not open")))?;
            // A command's file is this computer's: read here, or written here from what the device gives (files.rs).
            let file = if op == "command" { entry.descriptor.commands.iter().find(|command| params["name"] == command.name.as_str()).and_then(|command| command.file.clone()) } else { None };
            (entry.serving.clone(), file)
        };
        params["instance"] = json!(instance);
        params["plain"] = json!(true);
        let Some(file) = file else { return serving.request(&self.registry, op, params, Vec::new(), deadline) };
        let path = files::path(&params, &file)?;
        let lends = files::hand(&mut params, &file, &path, &self.registry)?;
        let reply = serving.request(&self.registry, op, params, lends, deadline)?;
        if file.direction == "write" { files::write(reply, &path) } else { Ok(reply) }
    }

    /// An opened instance joins the host, its outputs Stop all with it, and its commands the catalogue. One whose
    /// process has ended since it answered did not open: its loss would be told by nobody (`process_exited`).
    #[allow(clippy::too_many_arguments)]
    fn admit(self: &Arc<Self>, instance: &str, descriptor: Arc<TypeDescriptor>, serving: Serving, tunable: bool, snapshot: bool, reads: Vec<String>,
             device_info: Value) -> Result<(), CallError> {
        {
            let mut state = self.state.lock().unwrap();
            if serving.gone() { return Err(CallError::lost("the plugin process ended as it opened")); }
            for output in &descriptor.physical_outputs {
                let (weak, name, port) = (Arc::downgrade(self), instance.to_owned(), output.name.clone());
                self.safe.register(&format!("{instance}/{}", output.name), Arc::new(move || {
                    let inner = weak.upgrade().ok_or("the plugin host has closed")?;
                    inner.call(&name, "make_safe", json!({"output": port}), SAFE_DEADLINE).map(|_| ()).map_err(|error| error.to_string())
                }));
            }
            state.instances.insert(instance.to_owned(),
                Instance { descriptor: descriptor.clone(), serving, tunable, snapshot, reads, device_info, claims: Vec::new(), published: None, away: None,
                    local_requests: Arc::default(), run: None, prepared: HashMap::new() });
        }
        self.settled.notify_all();
        Ok(())
    }

    fn release_to(&self, pid: u32, names: Vec<String>) {
        let process = self.processes.lock().unwrap().get(&pid).cloned();
        // Posted: a release may be told from the plugin writer's own thread (a failed answer's blocks).
        if let Some(process) = process { process.post(&json!({"t": "evt", "op": "release", "p": {"blocks": names}}), |_| {}); }
    }

    /// `instance`, as process `pid` serves it (0: another core), leaves the host for `why`, its outputs Stop all with it;
    /// the run it was in has failed. That run is what this answers: its end is told (`run_lost`) once its instance's own
    /// has been. None: the instance had left already, and who took it out tells of it. `lets_go`: its process still
    /// holds it, and is to have let it go by then; no Open of it comes in between.
    fn forget(&self, instance: &str, pid: u32, why: &str, lets_go: Option<Instant>) -> Option<Option<Ended>> {
        // What it held is let go with the state free again.
        let (_entry, run) = {
            // A run its source began is told of first (`rounds`), then its end.
            let mut state = self.settled.wait_while(self.state.lock().unwrap(), |state| state.instances.get(instance)
                .and_then(|entry| entry.run.as_ref()).is_some_and(|run| !run.announced)).unwrap();
            if state.instances.get(instance)?.serving.pid() != pid { return None; }
            let run = state.leave(instance);
            let entry = state.instances.remove(instance)?;
            if let (Some(until), Some(process)) = (lets_go, entry.serving.process()) { process.releasing(instance, until); }
            for output in &entry.descriptor.physical_outputs { self.safe.unregister(&format!("{instance}/{}", output.name)); }
            (entry, run)
        };
        Some(run.map(|run| self.end(run, "failed", &json!({"error": why}))))
    }

    /// Tell the end of the run an instance was in when it left for `why` (`forget`), if it was in one.
    fn run_lost(&self, instance: &str, run: Option<Ended>, why: &str) {
        if let Some(run) = run { self.finished(instance, run, "failed", Value::Null, Some(json!({"type": "PluginLost", "message": why}))); }
    }

    /// A process nothing uses any more ends: none waits warm for the next open (no idle
    /// interpreter, no pre-warming). Marked retiring under its gate, so an open from now
    /// on starts a new one rather than joining it.
    fn release_process(&self, process: &Arc<PluginProcess>) {
        {
            let gate = self.gate(&process.key);
            let _held = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if !process.instances.lock().unwrap().is_empty() || process.users.load(Ordering::Acquire) > 0
                || process.retiring.swap(true, Ordering::AcqRel) { return; }
        }
        self.retire(process);
    }

    /// An instance whose call overran its deadline leaves its process, which carries on
    /// with the others, and fails; the process has [`LOST_RELEASE`] to let it go (`released`), else
    /// it is ended ([`Inner::end_to_release`]); it can be opened again.
    fn unresponsive(&self, process: &Arc<PluginProcess>, instance: &str) {
        let Some(descriptor) = self.state.lock().unwrap().instances.get(instance).map(|entry| entry.descriptor.clone()) else { return };
        let reason = format!("{instance} did not answer within its deadline; its plugin process lets it go within {} s or is ended, which releases it",
            LOST_RELEASE.as_secs());
        // Closed, or gone with its process, meanwhile: there is nothing left to let go.
        let Some(run) = self.forget(instance, process.pid(), &reason, Some(Instant::now() + LOST_RELEASE)) else { return };
        eprintln!("Plugin {}:{}: {reason}", process.key, process.pid());
        if descriptor.is_device() {
            zlc_core::journal::lifecycle("plugins", "device_unresponsive", json!({"instance": instance, "type_id": descriptor.type_id,
                "pid": process.pid(), "reason": reason}));
        }
        let _ = process.event("abandon", json!({"instance": instance}));
        process.instances.lock().unwrap().remove(instance);
        (self.events)(HostEvent::Failed { instance: instance.to_owned(), reason: reason.clone() });
        self.run_lost(instance, run, &reason);
        self.release_process(process);
        // It served nothing else: it has ended (`retire`), and what the instance held with it.
        if process.retiring.load(Ordering::Acquire) {
            (self.events)(HostEvent::DeviceLog { instance: instance.to_owned(),
                line: format!("its plugin process (pid {}), which served nothing else, was ended to release it", process.pid()) });
        }
    }

    /// A process that has not let go of `names` (instances taken out of it as unresponsive) in
    /// [`LOST_RELEASE`] is ended, as shutdown ends one that overruns: its handles close with it, and
    /// the instances it also served are displaced ([`HostEvent::Displaced`], `process_exited`).
    /// Marked under its gate, so no open joins it from then on; a successor of its key waits for it to be gone.
    fn end_to_release(&self, process: &Arc<PluginProcess>, names: &[String]) {
        let how = format!("killed: {} was not let go within {} s of not answering", names.join(", "), LOST_RELEASE.as_secs());
        {
            let gate = self.gate(&process.key);
            let _held = gate.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut ended_for = process.ended_for.lock().unwrap();
            if !ended_for.is_empty() || process.retiring.load(Ordering::Acquire) { return; }
            ended_for.extend(names.iter().cloned());
            process.ended_as(&how);
        }
        eprintln!("Plugin {}:{}: {how}", process.key, process.pid());
        if !process.kill(&how) {
            zlc_core::journal::lifecycle("plugins", "process_not_gone", json!({"key": process.key, "pid": process.pid(),
                "waited_s": KILL_WAIT.as_secs_f64(), "ended_by": process.ended_by()}));
        }
    }

    /// `instance`, if a process is still letting it go, once it has, or once that process has been
    /// ended: at most until its [`LOST_RELEASE`] has passed, or `deadline` from now.
    fn settle_release(&self, instance: &str, deadline: Duration) {
        let holding: Vec<_> = self.processes.lock().unwrap().values().filter(|process| process.is_releasing(instance)).cloned().collect();
        for process in holding {
            if !process.wait_released(instance, deadline) {
                let mut names = process.release_overdue();
                if !names.iter().any(|name| name == instance) { names.push(instance.to_owned()); }
                self.end_to_release(&process, &names);
            }
        }
    }

    /// Ask a process to exit, and kill it if it has not within [`RETIRE_ASK`]; a
    /// successor of its key waits for it to be gone ([`Inner::acquire`]).
    fn retire(&self, process: &Arc<PluginProcess>) {
        process.retiring.store(true, Ordering::Release);
        // Said before it is asked: it may be gone, and its end told, before the ask returns.
        process.ended_as("exited when asked");
        let _ = process.request("exit", json!({}), RETIRE_ASK);
        if !process.wait_exit(RETIRE_ASK) && !process.kill(&format!("killed: it did not exit within {:.0} s of being asked", RETIRE_ASK.as_secs_f64())) {
            zlc_core::journal::lifecycle("plugins", "process_not_gone", json!({"key": process.key, "pid": process.pid(),
                "waited_s": KILL_WAIT.as_secs_f64(), "ended_by": process.ended_by()}));
        }
        self.processes.lock().unwrap().remove(&process.pid());
    }

    /// End `run`, if `instance` is in it. None: it had ended already, and who ended it tells its end.
    fn end_run(&self, instance: &str, run: &str, outcome: &str, detail: &Value) -> Option<Ended> {
        let left = {
            let mut state = self.state.lock().unwrap();
            Self::run_named(&mut state, instance, run).ok()?;
            state.leave(instance)?
        };
        Some(self.end(left, outcome, detail))
    }

    /// End a run taken out of its instance ([`State::leave`]): its generation is sealed, and what it published stands
    /// until its node runs again or is closed.
    fn end(&self, run: RunState, outcome: &str, detail: &Value) -> Ended {
        let generation = run.generation.as_ref().map(|generation| {
            let mut sealed = detail.clone();
            sealed["status"] = json!(outcome);
            sealed["run"] = json!(run.id);
            sealed["origin"] = json!(run.origin.to_string());
            if let Err(error) = self.runtime.seal(generation, sealed) { eprintln!("Plugin run {} end: {error}", run.id); }
            generation.id().as_uuid().to_string()
        });
        Ended { run: run.id.clone(), generation }
    }

    fn process_exited(&self, process: &Arc<PluginProcess>, reason: String) {
        process.ended();
        self.process_resources.lock().unwrap().remove(&process.pid());
        self.registry.holder_gone(process.pid());
        let retiring = process.retiring.load(Ordering::Acquire);
        let names: Vec<String> = process.instances.lock().unwrap().iter().cloned().collect();
        // The channel closes when the interpreter ends; its launcher follows with its code. One
        // that closed its channel without ending (and that `retire` is not ending) is unusable: it goes.
        if !retiring && !process.wait_exit(RETIRE_ASK) {
            process.kill(&format!("killed: its channel closed and it had not exited {:.0} s later", RETIRE_ASK.as_secs_f64()));
        }
        let code = process.exit_code().map(|code| format!(" (exit code {code})")).unwrap_or_default();
        let tail = process.tail(6);
        let detail = if tail.is_empty() { format!("{reason}{code}") } else { format!("{reason}{code}; last log: {}", tail.join(" | ")) };
        // `expected`: it was asked to end (nothing used it any more, or the application closed); else it crashed.
        // `ended_by`: how the core ended it (asked, killed, the job terminated); none: it ended on its own.
        zlc_core::journal::lifecycle("plugins", "process_ended", json!({"key": process.key, "pid": process.pid(), "reason": reason,
            "exit_code": process.exit_code(), "expected": retiring, "ended_by": process.ended_by(), "instances": names, "last_log": process.tail(40)}));
        // Ended to release an instance that did not answer: that instance is let go now, and the
        // others it served are displaced, to be opened again.
        let ended_for = process.ended_for.lock().unwrap().clone();
        let why = if ended_for.is_empty() { detail } else {
            format!("its plugin process was ended to release {}, which did not answer; it opens again", ended_for.join(", "))
        };
        let left: Vec<_> = names.into_iter().filter_map(|name| { let run = self.forget(&name, process.pid(), &why, None)?; Some((name, run)) }).collect();
        let released: Vec<_> = {
            self.processes.lock().unwrap().remove(&process.pid());
            let mut state = self.state.lock().unwrap();
            state.requests.retain(|_, asked| !Arc::ptr_eq(&asked.process, process));
            let held: Vec<u64> = state.leases.iter().filter(|(_, (holder, _))| *holder == process.pid()).map(|(lease, _)| *lease).collect();
            held.into_iter().filter_map(|lease| state.leases.remove(&lease)).collect()
        };
        drop(released);
        for name in &ended_for {
            (self.events)(HostEvent::DeviceLog { instance: name.clone(), line: format!("its plugin process (pid {}) was ended to release it", process.pid()) });
        }
        // Every instance that is gone is told so before any run's end is: who acts on that end finds none of them open.
        if !retiring {
            for (instance, _) in &left {
                let (instance, reason) = (instance.clone(), why.clone());
                (self.events)(if ended_for.is_empty() { HostEvent::Failed { instance, reason } } else { HostEvent::Displaced { instance, reason } });
            }
        }
        for (instance, run) in left { self.run_lost(&instance, run, &why); }
    }

    // ------------------------------------------------------------ plugin -> core

    fn plugin_event(self: &Arc<Self>, process: &Arc<PluginProcess>, message: Value, lends: Vec<Arc<Lend>>) {
        let params = &message["p"];
        let text = |name: &str| params[name].as_str().unwrap_or("").to_owned();
        match message["op"].as_str().unwrap_or("") {
            // What a plugin says for the journal (`zlc_plugin.journal`): its own facts, at the time it observed them.
            "journal" => for line in params["lines"].as_array().into_iter().flatten() {
                let (Some(us), Some(event)) = (line["us"].as_u64(), line["ev"].as_str()) else { continue };
                let mut facts = line["facts"].clone();
                if facts.is_object() { facts["pid"] = json!(process.pid()); }
                zlc_core::journal::note_at(us, line["src"].as_str().unwrap_or("plugin"), event, facts);
            },
            // Only an open device of this process speaks for itself.
            // A device lent to another core speaks to that core (zlc-fabric).
            "device.notice" => {
                let instance = text("instance");
                let served = self.state.lock().unwrap().instances.get(&instance)
                    .filter(|entry| entry.descriptor.is_device() && entry.serving.pid() == process.pid()).map(|entry| entry.published.clone());
                match served {
                    Some(Some(forward)) => forward("device.notice", params, lends),
                    Some(None) => (self.events)(HostEvent::Notice { instance, name: text("name"), value: params["value"].clone(), lent: Lent(lends) }),
                    None => {}
                }
            }
            "release" => {
                let names: Vec<String> = params["blocks"].as_array().into_iter().flatten().filter_map(|name| name.as_str().map(str::to_owned)).collect();
                self.registry.released_by(process.pid(), &names);
                // Blocks the plugin has given back to the system: the core lets its mapping of each go too.
                let retired: Vec<String> = params["retired"].as_array().into_iter().flatten().filter_map(|name| name.as_str().map(str::to_owned)).collect();
                self.registry.retired(process.pid(), &retired);
                // The reads (and the blocks they free) are dropped after letting the lock go.
                let released: Vec<_> = {
                    let mut state = self.state.lock().unwrap();
                    params["leases"].as_array().into_iter().flatten().filter_map(Value::as_u64)
                        .filter(|lease| state.leases.get(lease).is_some_and(|(holder, _)| *holder == process.pid()))
                        .collect::<Vec<_>>().into_iter().filter_map(|lease| state.leases.remove(&lease)).collect()
                };
                drop(released);
            }
            "run.ready" => if self.current_run(&text("instance"), &text("run")) {
                (self.events)(HostEvent::RunReady { instance: text("instance"), run: text("run") });
            },
            "run.progress" => if self.current_run(&text("instance"), &text("run")) {
                (self.events)(HostEvent::RunProgress { instance: text("instance"), run: text("run"), message: text("message"),
                    current: params["current"].as_u64(), total: params["total"].as_u64() });
            },
            "run.finished" => {
                // Older/custom protocol implementations cannot choose their own
                // terminal result. Fail explicitly rather than leave a live run
                // waiting forever or bypass the Stop/terminal arbitration.
                let (instance, run) = (text("instance"), text("run"));
                let owned = self.state.lock().unwrap().instances.get(&instance).is_some_and(|entry| entry.serving.pid() == process.pid());
                let error = json!({"kind":"invalid", "message":"run.finished is no longer authoritative; use run.begin_terminal and run.finish"});
                if let Some(ended) = owned.then(|| self.end_run(&instance, &run, "failed", &json!({"error": error}))).flatten() {
                    self.finished(&instance, ended, "failed", Value::Null, Some(error));
                }
            }
            // An instance taken out of it as unresponsive has been let go: its call returned and its device closed.
            "released" => process.released(&text("instance")),
            // Its log, and whether its instrument is there, stay this core's too (the publishing
            // machine's row narrates them).
            op @ ("device.log" | "device.link") => if process.instances.lock().unwrap().contains(&text("instance")) {
                let forward = self.state.lock().unwrap().instances.get(&text("instance")).and_then(|entry| entry.published.clone());
                if let Some(forward) = forward { forward(op, params, Vec::new()); }
                if op == "device.link" { self.linked(&text("instance"), params); }
                else { (self.events)(HostEvent::DeviceLog { instance: text("instance"), line: text("line") }); }
            },
            other => eprintln!("Plugin {} sent unknown event {other}", process.key),
        }
    }

    /// What an open device says of its link to its instrument, kept for a core that takes the device later.
    fn linked(&self, instance: &str, params: &Value) {
        let Some(event) = link_event(instance.to_owned(), params) else { return };
        if let Some(entry) = self.state.lock().unwrap().instances.get_mut(instance) {
            entry.away = if let HostEvent::Disconnected { error, .. } = &event { Some(error.clone()) } else { None };
        }
        (self.events)(event);
    }

    fn current_run(&self, instance: &str, run: &str) -> bool {
        self.state.lock().unwrap().instances.get(instance).and_then(|entry| entry.run.as_ref()).is_some_and(|current| current.id == run)
    }

    fn plugin_request(self: &Arc<Self>, process: &Arc<PluginProcess>, message: Value, lends: Vec<Arc<Lend>>) {
        let id = message["id"].clone();
        let op = message["op"].as_str().unwrap_or("").to_owned();
        if op == "service" {
            let (inner, process) = (self.clone(), process.clone());
            self.service_calls.run(move || {
                let answer = inner.service_request(&process, &message["p"], lends);
                inner.answer(&process, &id, answer);
            });
            return;
        }
        if op == "device" {
            // Waiting for another plugin must not stop this one's channel.
            let (inner, process) = (self.clone(), process.clone());
            self.device_calls.run(move || {
                let answer = inner.route_device(&process, &message, lends);
                inner.answer(&process, &id, answer);
            });
            return;
        }
        let answer = match op.as_str() {
            "run.begin_terminal" | "run.finish" => self.lifecycle_request(process.pid(), &op, &message["p"]).map(|value| (value, Vec::new())),
            "run.begin" => self.run_begin(&message["p"]).map(|value| (value, Vec::new())),
            "run.commit" => self.run_commit(&message["p"], &lends).map(|value| (value, Vec::new())),
            "run.commit_events" => self.run_commit_events(&message["p"], &lends).map(|value| (value, Vec::new())),
            "runtime.read" => self.runtime_read(process, &message["p"]),
            "run.operator_input" | "run.artifact" | "run.artifacts" | "run.figure" | "run.animation" | "run.fit" | "run.acquire" | "run.snapshot" | "core" => {
                // The application answers these (respond); the run's thread waits.
                let params = &message["p"];
                let (instance, run) = (params["instance"].as_str().unwrap_or("").to_owned(), params["run"].as_str().unwrap_or("").to_owned());
                let mut state = self.state.lock().unwrap();
                // A draft query's `core` (zlc_plugin.core) has no run: the request carries
                // run "", and the application answers reads only.
                let drafted = op == "core" && params["run"].is_null() && state.instances.contains_key(&instance);
                let origin = if drafted { Ok(Origin::Operator) } else { Self::run_of(&mut state, params).map(|current| current.origin.clone()) };
                match origin {
                    Ok(origin) => {
                        let ticket = state.ticket();
                        state.requests.insert(ticket, Asked { process: process.clone(), id, instance: instance.clone() });
                        drop(state);
                        (self.events)(HostEvent::Request { instance, run, ticket, op: op.clone(), params: params.clone(), origin, lent: Lent(lends) });
                        return;
                    }
                    Err(error) => Err(error),
                }
            }
            other => Err(CallError::new(ErrorKind::UnknownOp, format!("the core has no operation {other:?}"))),
        };
        self.answer(process, &id, answer);
    }

    fn answer(&self, process: &PluginProcess, id: &Value, answer: Result<(Value, Vec<String>), CallError>) {
        let message = match answer {
            Ok((value, blocks)) => json!({"t": "res", "id": id, "ok": value, "blocks": blocks}),
            Err(error) => json!({"t": "res", "id": id, "error": error.wire()}),
        };
        // Queued, never waited for: whoever answers (the window's turn, a read loop) goes on at once.
        // A frame the writer could not write gives its blocks back and is said, from the writer.
        let blocks: Vec<_> = message["blocks"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
        let (registry, pid, key) = (self.registry.clone(), process.pid(), process.key.clone());
        process.post(&message, move |error| {
            registry.released_by(pid, &blocks);
            eprintln!("Plugin {key} answer: {error}");
        });
    }

    fn run_of<'a>(state: &'a mut State, params: &Value) -> Result<&'a mut RunState, CallError> {
        let instance = params["instance"].as_str().unwrap_or("");
        let run = params["run"].as_str().unwrap_or("");
        Self::run_named(state, instance, run)
    }

    fn run_named<'a>(state: &'a mut State, instance: &str, run: &str) -> Result<&'a mut RunState, CallError> {
        state.instances.get_mut(instance).and_then(|entry| entry.run.as_mut()).filter(|current| current.id == run)
            .ok_or_else(|| CallError::new(ErrorKind::StaleRun, format!("{run} is not {instance}'s current run")))
    }

    fn run_begin(&self, params: &Value) -> Result<Value, CallError> {
        let mut declarations = Vec::new();
        for output in params["outputs"].as_array().ok_or_else(|| CallError::new(ErrorKind::Invalid, "run.begin needs outputs"))? {
            let name = output["name"].as_str().ok_or_else(|| CallError::new(ErrorKind::Invalid, "an output needs a name"))?;
            let schema = wire::schema_from_tree(&output["schema"]).map_err(|error| CallError::new(ErrorKind::Invalid, format!("{name}: {error}")))?;
            let storage = match output["storage"].as_str() {
                Some("latest") => Storage::Latest, Some("finite") => Storage::Finite,
                other => return Err(CallError::new(ErrorKind::Invalid, format!("{name}: unknown storage {other:?}"))),
            };
            declarations.push((name.to_owned(), schema, storage));
        }
        self.begin_outputs(params, declarations)
    }

    /// One declaration path for plugin-created and core-created schemas. Native
    /// services do not serialize a schema merely to decode it back in this process.
    fn begin_outputs(&self, params: &Value, declarations: Vec<(String, Arc<DatasetSchema>, Storage)>) -> Result<Value, CallError> {
        let instance = params["instance"].as_str().unwrap_or("").to_owned();
        let mut outputs = HashMap::new();
        let mut state = self.state.lock().unwrap();
        let display_name = state.names.get(&instance).cloned().unwrap_or_else(|| public_instance(&instance).to_owned());
        let run = Self::run_of(&mut state, params)?;
        if run.generation.is_some() { return Err(CallError::new(ErrorKind::Refused, "this run already declared its outputs")); }
        let whole = run.fed.whole;
        let declarations = declarations.into_iter().map(|(name, schema, storage)| {
            let storage = if whole { Storage::Snapshot } else { storage };
            let signal: Arc<str> = run.signals.get(&name).cloned().unwrap_or_else(|| format!("{}/{name}", public_instance(&instance))).into();
            outputs.insert(name, OutputState { signal: signal.clone(), schema: schema.clone(), storage, chunk: None });
            Declaration { signal, schema, storage }
        }).collect();
        // Scientific facts belong to the plugin; identity and the name at declaration belong to the host,
        // and the acquisition state to the core: plugin-authored `apparatus` is not authoritative.
        let mut record = if params["record"].is_object() { params["record"].clone() } else { json!({}) };
        record["node"] = json!(public_instance(&instance));
        record["node_name"] = json!(display_name);
        match &run.apparatus {
            Some(bench) => record["apparatus"] = bench.clone(),
            None => if let Some(fields) = record.as_object_mut() { fields.remove("apparatus"); },
        }
        // A run consuming a source commits each result with the event it is of: the
        // Runtime selects a picture and its judgement as one shot through this route.
        let generation = match run.fed.route.clone() {
            Some((source, of)) => self.runtime.begin_consuming(public_instance(&instance), declarations, record, source, of, run.fed.follower),
            None => self.runtime.begin(public_instance(&instance), declarations, record),
        }.map_err(|error| CallError::from(error.to_string()))?;
        let id = generation.id().as_uuid().to_string();
        run.generation = Some(generation);
        run.starting = None;
        run.outputs = outputs;
        Ok(json!({"generation": id}))
    }

    fn run_commit(&self, params: &Value, lends: &[Arc<Lend>]) -> Result<Value, CallError> {
        let invalid = |message: String| CallError::new(ErrorKind::Invalid, message);
        let mut names = HashMap::new();
        let (generation, inputs, parents) = {
            let mut state = self.state.lock().unwrap();
            let parents = params["parents"].as_array().into_iter().flatten().filter_map(Value::as_u64)
                .map(|lease| state.leases.get(&lease).map(|(_, read)| read.anchor().clone())
                    .ok_or_else(|| invalid(format!("parent lease {lease} is not held"))))
                .collect::<Result<Vec<_>, _>>()?;
            let run = Self::run_of(&mut state, params)?;
            let generation = run.generation.clone().ok_or_else(|| invalid("run.commit before run.begin".into()))?;
            let mut inputs = Vec::new();
            for entry in params["inputs"].as_array().ok_or_else(|| invalid("run.commit needs inputs".into()))? {
                let name = entry["output"].as_str().unwrap_or("");
                let output = run.outputs.get_mut(name).ok_or_else(|| invalid(format!("{name} was not declared at run.begin")))?;
                let schema = output.event_schema(name, entry).map_err(invalid)?;
                let data = wire::decode_block(&entry["data"], schema, lends).map_err(|error| invalid(format!("{name}: {error}")))?;
                let ordinal = entry["ordinal"].as_u64().ok_or_else(|| invalid(format!("{name}: an event needs its ordinal")))?;
                let origin = match &entry["origin"] {
                    Value::Null => None,
                    value => Some(serde_json::from_value::<[usize; 2]>(value.clone()).map_err(|error| invalid(format!("{name} origin: {error}")))?),
                };
                // The protocol stamps a shot by output name in the bundle's metadata.
                let shot_time = match &params["metadata"]["shot_time_seconds"][name] {
                    Value::Null => None,
                    value => Some(value.as_f64().ok_or_else(|| invalid(format!("{name}: a shot time is a number of seconds")))?),
                };
                names.insert(output.signal.clone(), name.to_owned());
                inputs.push(output.input(name, ordinal, data, origin, shot_time).map_err(invalid)?);
            }
            (generation, inputs, parents)
        };
        let metadata = if params["metadata"].is_object() { params["metadata"].clone() } else { json!({}) };
        zlc_core::record_fields::admit(&format!("run.commit of {}", generation.owner()), &metadata).map_err(invalid)?;
        let delivery = self.runtime.commit(&generation, &Bundle { inputs, metadata, parents })
            .map_err(|error| CallError::from(error.to_string()))?;
        let keys: serde_json::Map<String, Value> = delivery.publications.iter().map(|publication| {
            let key = publication.key();
            (names[&key.signal].clone(), json!({"generation": key.generation.as_uuid().to_string(), "signal": key.signal.as_ref(),
                          "revision": key.revision, "ordinal": key.ordinal}))
        }).collect();
        Ok(Value::Object(keys))
    }

    /// Consecutive events of a run in one message (PLUGIN_PROTOCOL.md §5): each the
    /// event `run_commit` would make of it.
    fn run_commit_events(&self, params: &Value, lends: &[Arc<Lend>]) -> Result<Value, CallError> {
        let invalid = |message: String| CallError::new(ErrorKind::Invalid, message);
        let column = |field: &str, expected: usize| -> Result<Option<AnyBuffer>, CallError> {
            if params[field].is_null() { return Ok(None); }
            let column = wire::array(&params[field], lends).map_err(|error| invalid(format!("{field}: {error}")))?;
            if column.shape.first() != Some(&expected) { return Err(invalid(format!("{field} needs one row per event"))); }
            Ok(Some(column.values))
        };
        let count = params["count"].as_u64().filter(|count| *count > 0).ok_or_else(|| invalid("run.commit_events needs a count".into()))? as usize;
        let Some(AnyBuffer::U64(ordinals)) = column("ordinals", count)? else { return Err(invalid("run.commit_events needs u64 ordinals".into())); };
        let times = match column("shot_times", count)? {
            None => None, Some(AnyBuffer::F64(times)) => Some(times),
            Some(_) => return Err(invalid("shot times are float64 seconds".into())),
        };
        let origins = match column("origins", count)? {
            None => None, Some(AnyBuffer::U64(origins)) if origins.len() == 2 * count => Some(origins),
            Some(_) => return Err(invalid("origins are (count, 2) u64".into())),
        };
        let records = match &params["records"] {
            Value::Null => None,
            Value::Array(records) if records.len() == count => Some(records),
            _ => return Err(invalid("records needs one record per event".into())),
        };
        let entries = params["inputs"].as_array().filter(|entries| !entries.is_empty()).ok_or_else(|| invalid("run.commit_events needs inputs".into()))?;
        let (generation, outputs) = {
            let mut state = self.state.lock().unwrap();
            let run = Self::run_of(&mut state, params)?;
            let generation = run.generation.clone().ok_or_else(|| invalid("run.commit_events before run.begin".into()))?;
            let mut outputs = Vec::with_capacity(entries.len());
            for entry in entries {
                let name = entry["output"].as_str().unwrap_or("");
                let output = run.outputs.get_mut(name).ok_or_else(|| invalid(format!("{name} was not declared at run.begin")))?;
                let schema = output.event_schema(name, entry).map_err(invalid)?;
                let blocks = wire::decode_events(&entry["data"], &schema, count, lends).map_err(|error| invalid(format!("{name}: {error}")))?;
                outputs.push((name.to_owned(), output.clone(), blocks));
            }
            (generation, outputs)
        };
        let mut blocks: Vec<_> = outputs.iter().map(|(.., blocks)| blocks.iter()).collect();
        let bundles = (0..count).map(|index| {
            let mut metadata = serde_json::Map::new();
            // An event with nothing to record has no record.
            if let Some(record) = records.map(|records| &records[index]).filter(|record| record.as_object().is_some_and(|fields| !fields.is_empty())) {
                metadata.insert("records".into(), Value::Object(outputs.iter().map(|(name, ..)| (name.clone(), record.clone())).collect()));
            }
            let time = times.as_ref().map(|times| times.as_slice()[index]);
            if let Some(time) = time {
                metadata.insert("shot_time_seconds".into(), Value::Object(outputs.iter().map(|(name, ..)| (name.clone(), json!(time))).collect()));
            }
            let origin = origins.as_ref().map(|origins| [origins.as_slice()[2 * index] as usize, origins.as_slice()[2 * index + 1] as usize]);
            let inputs = outputs.iter().zip(&mut blocks).map(|((name, output, _), blocks)|
                output.input(name, ordinals.as_slice()[index], blocks.next().expect("one block per event").clone(), origin, time)).collect::<Result<_, _>>()?;
            Ok(Bundle { inputs, metadata: Value::Object(metadata), parents: Vec::new() })
        }).collect::<Result<Vec<_>, String>>().map_err(invalid)?;
        let producer = format!("run.commit_events of {}", generation.owner());
        for bundle in &bundles { zlc_core::record_fields::admit(&producer, &bundle.metadata).map_err(invalid)?; }
        self.runtime.commit_events(&generation, &bundles)
            .map_err(|error| CallError::from(error.to_string()))?;
        Ok(Value::Null)
    }

    fn runtime_read(&self, process: &Arc<PluginProcess>, params: &Value) -> Result<(Value, Vec<String>), CallError> {
        let invalid = |message: String| CallError::new(ErrorKind::Invalid, message);
        let asked = params["signal"].as_str().ok_or_else(|| invalid("runtime.read needs a signal".into()))?;
        // A run reads an output of its own by `<instance>/<output>`: the signal it publishes it as.
        let own = {
            let mut state = self.state.lock().unwrap();
            let instance = params["instance"].as_str().unwrap_or("");
            asked.strip_prefix(&format!("{}/", public_instance(instance))).and_then(|output| Self::run_of(&mut state, params).ok()
                .and_then(|run| run.outputs.get(output).map(|declared| declared.signal.to_string())))
        };
        let signal = own.as_deref().unwrap_or(asked);
        // Nobody has published it yet, or its run is gone: it holds nothing, which is an answer.
        let Some(description) = self.runtime.signals().into_iter().rev().find(|item| item.signal.as_ref() == signal) else { return Ok((Value::Null, Vec::new())) };
        let generation = description.generation.clone();
        let read = match params["mode"].as_str().unwrap_or("event") {
            "event" => self.runtime.read_latest(&generation, signal).map(Read::from_event),
            "dataset" => self.runtime.read_views(&[(generation, signal.into(), None)]).remove(0),
            "window" => {
                let width = params["width"].as_u64().filter(|width| *width > 0).ok_or_else(|| invalid("a window read needs a width".into()))? as usize;
                // The run keeps the history it reads; retention starts with this lease.
                let lease = self.runtime.retain_history(&generation, signal, width).map_err(|error| CallError::from(error.to_string()))?;
                let mut state = self.state.lock().unwrap();
                if let Ok(run) = Self::run_of(&mut state, params) { run.histories.push(lease); }
                drop(state);
                self.runtime.read_window(&generation, signal, width).map(Read::from_window)
            }
            other => return Err(invalid(format!("unknown read mode {other:?}"))),
        };
        match read {
            Err(RuntimeError::NoData) => Ok((Value::Null, Vec::new())),
            read => Ok((self.encode_read(process.pid(), read.map_err(|error| CallError::from(error.to_string()))?, None)?, Vec::new())),
        }
    }

    /// One read for plugin `holder`, leased until the plugin releases it (§6).
    /// A finite event also states its run's canonical schema and its placement.
    /// With `refs` (a run's deliveries) each schema and the source run's record are named by
    /// number, the lineage is left out (the SDK makes no `Read` of a delivery), and the dataset of
    /// a finite run is the stretch of it the run got over, placed as an event is: a processor has
    /// nothing to work out for what was never taken.
    fn encode_read(&self, holder: u32, read: Read, mut refs: Option<&mut RunRefs>) -> Result<Value, CallError> {
        let registry = &self.registry;
        let delivered = refs.is_some();
        let encode = |origin: [usize; 2], block: &zlc_core::dataset::DataBlock| -> Result<Value, String> {
            Ok(json!({"origin": origin, "extent": [block.schema().domain(DomainRole::Repeat).size(), block.schema().domain(DomainRole::Point).size()],
                      "data": wire::encode_block(block, registry, holder)?}))
        };
        // `field` whole, or `<field>_ref` into the run's schemas.
        let mut name_schema = |target: &mut Value, field: &str, schema: &Arc<DatasetSchema>| match refs.as_deref_mut() {
            Some(refs) => target[format!("{field}_ref")] = json!(refs.reference(schema)),
            None => target[field] = wire::schema_tree(schema),
        };
        let mut placement = Value::Null;
        let mut schema = read.schema().clone();
        let (segments, window) = match read.kind() {
            ReadKind::Event(event) => {
                let data = event.data().expect("event read has data");
                if let Some(canonical) = event.canonical() {
                    let origin = canonical.segments().find(|segment| Arc::ptr_eq(segment.data(), data)).map(|segment| segment.origin());
                    placement = json!({"cell_origin": origin});
                    name_schema(&mut placement, "canonical_schema", canonical.schema());
                }
                (vec![encode([0, 0], data)?], Value::Null)
            }
            ReadKind::Canonical(event) => {
                let snapshot = event.canonical().expect("canonical read");
                // The whole dataset is its own canonical placement.
                let mut first = [0, 0];
                if let Some((from, end)) = snapshot.reached().filter(|_| delivered && event.storage() == Storage::Finite) {
                    let rows = SelectedIndices::rows(&schema, Indices::Range(from[0], end[0]), Indices::Range(from[1], end[1]));
                    (first, schema) = (from, restricted_schema(&schema, &rows).map_err(|error| error.to_string())?);
                }
                placement = json!({"cell_origin": first});
                name_schema(&mut placement, "canonical_schema", snapshot.schema());
                (snapshot.segments().map(|segment| encode([segment.origin()[0] - first[0], segment.origin()[1] - first[1]], segment.data())).collect::<Result<Vec<_>, _>>()?,
                 snapshot.window().map_or(Value::Null, |(start, latest)| json!([start, latest])))
            }
            ReadKind::Window(window) => {
                let segments = window.entries().iter().map(|entry| {
                    let origin = window.placement(entry).ok_or("Publication is outside its window")?;
                    encode(origin, entry.data().ok_or("History entry has no payload")?)
                }).collect::<Result<Vec<_>, String>>()?;
                let ordinal = read.key().ordinal.unwrap_or(0) as i128;
                (segments, json!([ordinal + 1 - window.entries().len().max(1) as i128, ordinal]))
            }
        };
        let key_json = |key: &zlc_core::runtime::PublicationKey| json!({"generation": key.generation.as_uuid().to_string(),
            "signal": key.signal.as_ref(), "revision": key.revision, "ordinal": key.ordinal});
        let anchor = read.anchor();
        let mut answer = json!({"key": key_json(read.key()), "window": window,
            "segments": segments, "metadata": anchor.event().metadata, "placement": placement});
        name_schema(&mut answer, "schema", &schema);
        match refs {
            Some(refs) => answer["run_record_ref"] = json!(refs.record(anchor.run())),
            None => {
                // Its ancestry, nearest first, each publication once (v2 walked direct_parent_publications).
                let (mut lineage, mut seen) = (Vec::new(), std::collections::HashSet::new());
                let mut pending: std::collections::VecDeque<_> = anchor.event().parents.iter().collect();
                while let Some(parent) = pending.pop_front() {
                    if !seen.insert(&parent.key) { continue; }
                    lineage.push(json!({"key": key_json(&parent.key), "run_record": parent.run.metadata, "event_record": parent.event.metadata}));
                    pending.extend(parent.event.parents.iter());
                }
                answer["run_record"] = anchor.run().metadata.clone();
                answer["lineage"] = json!(lineage);
            }
        }
        let mut state = self.state.lock().unwrap();
        state.next_lease += 1;
        let lease = state.next_lease;
        state.leases.insert(lease, (holder, read));
        answer["lease"] = json!(lease);
        Ok(answer)
    }

    /// A node calls a device it claimed; the reply's blocks pass to the node.
    fn route_device(&self, node: &Arc<PluginProcess>, message: &Value, lends: Vec<Arc<Lend>>) -> Result<(Value, Vec<String>), CallError> {
        let params = &message["p"];
        let argument = params["argument"].as_str().unwrap_or("");
        let method = params["method"].as_str().unwrap_or("").to_owned();
        let (device, serving) = {
            let mut state = self.state.lock().unwrap();
            // A draft query (no run) reads the devices its draft names, as v2's
            // declare_outputs read `source.outputs`: reads only, nothing claimed.
            let drafted = params["run"].is_null();
            let mut reading = drafted;
            let device = if drafted {
                params["device"].as_str().filter(|device| state.instances.get(*device).is_some_and(|entry| entry.descriptor.is_device()))
                    .ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("a draft query names no open device as {argument:?}")))?.to_owned()
            } else {
                let run = Self::run_of(&mut state, params)?;
                reading = run.reads.contains(argument);
                run.devices.get(argument).cloned()
                    .ok_or_else(|| CallError::new(ErrorKind::NotClaimed, format!("this run has no device {argument:?}")))?
            };
            let entry = state.instances.get(&device).ok_or_else(|| CallError::lost(format!("{device} is no longer open")))?;
            if reading && !descriptor::method_reads(&method, &entry.reads) {
                return Err(CallError::new(ErrorKind::Refused, if drafted { format!("a draft query only reads {device}; {method} is not a read") }
                    else { format!("this run only reads {device}; {method} is not a read") }));
            }
            (device, entry.serving.clone())
        };
        // The node's lends in its arguments pass to the device as the device's holds
        // (to a remote device, as the bytes of its blocks).
        let deadline = message["deadline_ms"].as_u64().map_or(CALL_DEADLINE, Duration::from_millis);
        let began = Instant::now();
        let reply = serving.request(&self.registry, "spi", json!({"instance": device, "method": method,
            "args": params["args"], "kwargs": params["kwargs"]}), lends, deadline);
        // What a node's run asks of a device it claims (a draft query's read has no run). The same call
        // made again and again with nothing going wrong -- a capture polling its camera -- is one line when
        // it begins and one, with how often and its slowest, when something else follows it.
        let ms = began.elapsed().as_secs_f64() * 1e3;
        let failed = reply.as_ref().err().map(|error| error.message.clone());
        let said = {
            let mut repeated = self.repeated.lock().unwrap_or_else(|error| error.into_inner());
            match repeated.get_mut(&device) {
                Some((again, times, slowest)) if failed.is_none() && *again == method => { *times += 1; *slowest = slowest.max(ms); None }
                held => {
                    let before = held.filter(|(_, times, _)| *times > 0).map(|(method, times, slowest)| (method.clone(), *times, *slowest));
                    repeated.insert(device.clone(), (method.clone(), 0, 0.0));
                    Some(before)
                }
            }
        };
        if let Some(before) = said {
            if let Some((again, times, slowest)) = before {
                zlc_core::journal::note("plugins", "device_repeated", json!({"device": device, "method": again, "times": times, "slowest_ms": slowest}));
            }
            zlc_core::journal::note("plugins", "device", json!({"device": device, "method": method, "run": params["run"], "ms": ms, "error": failed}));
        }
        let reply = reply?;
        let returned: Vec<String> = reply.lends.iter().map(|lend| lend.name().to_owned()).collect();
        for name in &returned { self.registry.hold_for(node.pid(), name)?; }
        Ok((reply.value, returned))
    }

    /// Follow a node's dataset input: its source signal, or with `select_bundle` every output of that
    /// signal's producer, delivered together as one bundle; the run that stands now read from `start`,
    /// an exact input's, as v2's follow queue.
    fn follow_source(&self, input: Option<&Value>, signal: Option<&str>, start: Start) -> Result<Following, CallError> {
        let invalid = |message: &str| CallError::new(ErrorKind::Invalid, message);
        let input = input.ok_or_else(|| invalid("the node has no enabled dataset input"))?;
        let signal = signal.ok_or_else(|| invalid("a processor run needs its source signal"))?;
        let failed = |error: RuntimeError| CallError::from(format!("{signal}: {error}"));
        let bundle = input["select_bundle"] == true;
        let (policy, start) = if input["delivery"] == "latest" { (DeliveryPolicy::Latest, Start::Current) } else { (DeliveryPolicy::Follow, start) };
        let runs = Arc::new(self.runtime.follow(signal, bundle, ReadMode::Event, policy, start).map_err(failed)?);
        let input = Arc::new(InputSpec { name: input["name"].as_str().unwrap_or("source").to_owned(), bundle });
        let mut following = Following { runs, standing: None, input };
        following.standing = following.next(Duration::ZERO).map_err(failed)?;
        // Sealed, a finite run is one whole dataset.
        if let Some(standing) = &mut following.standing {
            let members: Vec<_> = self.runtime.signals().into_iter()
                .filter(|item| item.generation.id() == standing.generation && (bundle || item.signal.as_ref() == signal)).collect();
            if members.iter().any(|item| item.signal.as_ref() == signal && item.sealed && item.finite) {
                let views: Vec<_> = members.into_iter().filter(|item| item.published).map(|item| (item.generation, item.signal, None)).collect();
                match self.runtime.read_views(&views).into_iter().collect() {
                    Ok(reads) => standing.feed = Feed::Sealed(reads),
                    // Gone this moment: what was kept of it says so after its events.
                    Err(RuntimeError::UnknownGeneration) => {}
                    Err(error) => return Err(failed(error)),
                }
            }
        }
        Ok(following)
    }

    /// The type of an open node of this core.
    fn node_type(&self, instance: &str) -> Result<Arc<TypeDescriptor>, CallError> {
        let state = self.state.lock().unwrap();
        let entry = state.instances.get(instance).ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not open")))?;
        if entry.descriptor.is_device() { return Err(CallError::new(ErrorKind::Invalid, format!("{instance} is a device, not a node"))); }
        Ok(entry.descriptor.clone())
    }

    /// Admit `run` as the one `instance` is in, with the devices it claims, all under one lock: the process to
    /// start it in (`start`) and what that is told of its devices. `announced`: the application knows of it.
    fn enter(state: &mut State, instance: &str, run: &str, request: &RunRequest, starting: Starting, fed: Fed, announced: bool) -> Result<(Arc<PluginProcess>, Value), CallError> {
        let entry = state.instances.get(instance).ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not open")))?;
        if entry.run.is_some() { return Err(CallError::new(ErrorKind::Refused, format!("{instance} is already running"))); }
        let process = entry.serving.process().cloned().ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{instance} is not a node of this core")))?;
        let mut devices = serde_json::Map::new();
        for (argument, device) in &request.devices {
            let target = state.instances.get(device).filter(|target| target.descriptor.is_device())
                .ok_or_else(|| CallError::new(ErrorKind::Invalid, format!("{device} is not an open device")))?;
            let exclusive = !request.shared.contains(argument) && !request.reads.contains(argument);
            if let Some((owner, _)) = target.claims.iter().find(|(_, held)| exclusive && *held) {
                return Err(CallError::new(ErrorKind::Refused, format!("{device} is claimed by run {owner}")));
            }
            if target.published.is_some() && !request.reads.contains(argument) { return Err(published_refusal(device)); }
            devices.insert(argument.clone(), json!({"instance": device, "role": request.device_labels.get(device).unwrap_or(device), "type_id": target.descriptor.type_id,
                "capabilities": target.descriptor.capabilities, "tunable": target.tunable, "reads": target.reads,
                "units": request.device_units.get(device).cloned().unwrap_or_default()}));
        }
        for (argument, device) in request.devices.iter().filter(|(argument, _)| !request.reads.contains(*argument)) {
            state.instances.get_mut(device).unwrap().claims.push((run.to_owned(), !request.shared.contains(argument)));
        }
        state.instances.get_mut(instance).unwrap().run = Some(RunState { id: run.to_owned(), origin: request.origin.clone(),
            devices: request.devices.clone(), reads: request.reads.clone(), signals: request.outputs.clone(), starting: Some(starting), generation: None, fed, outputs: HashMap::new(),
            histories: Vec::new(), apparatus: None, stop: RunStop(Arc::default()), lifecycle: lifecycle::RunLifecycle::default(), resources: Default::default(), announced });
        state.untold.insert(instance.to_owned(), run.to_owned());
        Ok((process, Value::Object(devices)))
    }

    /// Start the plugin's side of an admitted run. One that does not start is the caller's to end.
    fn start(&self, instance: &str, run: &str, process: &Arc<PluginProcess>, devices: Value, request: &RunRequest) -> Result<(), CallError> {
        process.request("run.start", json!({"instance": instance, "run": run, "values": request.values,
            "devices": devices, "resources": request.resources, "source_signal": request.source_signal, "prepared": request.prepared,
            "run_directory": request.run_directory, "origin": request.origin.to_string(), "record_devices": request.record_devices}), CALL_DEADLINE)?;
        // A Stop asked meanwhile may have come to a plugin that did not know the run yet: it is told again.
        let stopping = Self::run_named(&mut self.state.lock().unwrap(), instance, run).is_ok_and(|run| run.stop.0.load(Ordering::Relaxed));
        if stopping { process.post(&stop_event(instance, run), |_| {}); }
        Ok(())
    }

    /// Tell the application how a run ended.
    fn finished(&self, instance: &str, ended: Ended, outcome: &str, result: Value, error: Option<Value>) {
        let Ended { run, generation } = ended;
        (self.events)(HostEvent::RunFinished { instance: instance.to_owned(), run: run.clone(), outcome: outcome.to_owned(), result, error, generation });
        self.told(instance, &run);
    }

    /// Let go of a run its plugin built and nothing is to start. Nobody waits for that: a plugin that did not
    /// answer a start does not answer this one either.
    fn discard(&self, instance: &str, prepared: Option<String>) {
        let process = self.state.lock().unwrap().instances.get(instance).and_then(|entry| entry.serving.process().cloned());
        if let (Some(token), Some(process)) = (prepared, process) { process.ask("run.discard", json!({"instance": instance, "prepared": token})); }
    }

    /// The application has been told that `run` ended: a processor that follows can go into its next one,
    /// which it is told of after that.
    fn told(&self, instance: &str, run: &str) {
        let mut state = self.state.lock().unwrap();
        if state.untold.get(instance).is_some_and(|last| last == run) { state.untold.remove(instance); }
        drop(state);
        self.settled.notify_all();
    }
}

impl RunState {
    /// The run is asked to stop; false when its end is already decided.
    fn ask_stop(&mut self) -> bool {
        let asked = self.lifecycle.request_stop();
        if asked { self.stop.0.store(true, Ordering::Relaxed); }
        asked
    }

    /// Why the run gets none of what it waits for to go on with: its Stop once it was told, for it then goes on with
    /// nothing, whatever `error` was in the way.
    fn refusal(&self, error: String) -> CallError {
        native_input::check_stop(&self.stop.0).err().unwrap_or_else(|| CallError::new(ErrorKind::Refused, error))
    }
}

fn stop_event(instance: &str, run: &str) -> Value { json!({"t": "evt", "op": "run.stop", "p": {"instance": instance, "run": run}}) }

/// How long a thread feeding runs waits at a time before it looks whether it still should.
const FEED_SLICE: Duration = Duration::from_millis(250);

/// A following processor's runs ([`PluginHost::follow`]), one for each run of its source that has anything to
/// evaluate, in the order those began, for as long as its order stands. The core keeps each of its source's
/// from the first event (`Runtime::follow`), so none is short however late the processor comes to it. What a
/// run that failed left of its source's goes with it. `first`: the one started with the order.
fn rounds(weak: &Weak<Inner>, instance: &str, order: u64, mut request: RunRequest, mut following: Following, mut first: Option<Starting>) {
    let mut next: Option<Source> = None;
    while let Some(inner) = weak.upgrade() {
        if !inner.state.lock().unwrap().follows(instance, order) { break; }
        let Some(source) = &next else {
            drop(inner);
            match following.next(FEED_SLICE) { Ok(run) => next = run, Err(_) => break }
            continue;
        };
        match source.begun(FEED_SLICE) { None => continue, Some(false) => { next = None; continue; } Some(true) => {} }
        // It begins once the end of the last has been told and it is open: the application opens one
        // lost with its process again, and nothing is begun in it meanwhile.
        let run = uuid::Uuid::new_v4().to_string();
        let entered = {
            let state = inner.state.lock().unwrap();
            let (mut state, waited) = inner.settled.wait_timeout_while(state, FEED_SLICE, |state| state.follows(instance, order)
                && (state.untold.contains_key(instance) || state.instances.get(instance).is_none_or(|entry| entry.serving.gone()))).unwrap();
            if waited.timed_out() || !state.follows(instance, order) { continue; }
            request.prepared = state.take_prepared(instance, order);
            let starting = first.take().unwrap_or_else(|| inner.runtime.starting(request.signals()));
            Inner::enter(&mut state, instance, &run, &request, starting, source.fed(request.source_signal.as_deref()), false)
        };
        let of = inner.runtime.whole(request.source_signal.as_deref().unwrap_or_default(), source.generation);
        (inner.events)(HostEvent::Followed { instance: instance.to_owned(), order, run: run.clone(), of });
        if let Ok(run) = Inner::run_named(&mut inner.state.lock().unwrap(), instance, &run) { run.announced = true; }
        inner.settled.notify_all();
        let source = next.take().expect("the run it begins on");
        let (error, ended) = match entered {
            Ok((process, devices)) => match inner.start(instance, &run, &process, devices, &request) {
                Ok(()) => { drop(inner); deliver(weak, instance, &run, &process, source); continue; }
                Err(error) => {
                    // The application knows of it: lost with its process, it is told of with its instance (`process_exited`).
                    let here = process.alive.load(Ordering::Acquire);
                    let ended = here.then(|| inner.end_run(instance, &run, "failed", &json!({"error": error.message}))).flatten();
                    (error, ended)
                }
            },
            // It was never in it: nobody else tells its end.
            Err(error) => (error, Some(Ended { run, generation: None })),
        };
        inner.discard(instance, request.prepared.take());
        if let Some(ended) = ended {
            inner.finished(instance, ended, "failed", Value::Null, Some(json!({"type": error.kind.name(), "message": error.message})));
        }
    }
    // What was prepared for it and no round took.
    if let Some(inner) = weak.upgrade() {
        let unused = inner.state.lock().unwrap().take_prepared(instance, order);
        inner.discard(instance, unused);
    }
}

/// A delivery waits as long as its run: answered when the run takes it, refused
/// (`stale_run`) when the run ends first, lost with the process. How long a run
/// leaves its input waiting says nothing about the process's health.
const DELIVERY_WAIT: Duration = Duration::from_secs(7 * 24 * 3600);

/// Where one run's deliveries go.
struct Feeder<'a> { weak: &'a Weak<Inner>, process: &'a PluginProcess, instance: &'a str, run: &'a str, refs: RunRefs }

impl Feeder<'_> {
    /// The host, while the run is there to take a delivery.
    fn host(&self) -> Option<Arc<Inner>> {
        self.weak.upgrade().filter(|inner| inner.current_run(self.instance, self.run) && self.process.alive.load(Ordering::Acquire))
    }

    /// Send a delivery and wait until the run has taken it; false when it refused it or is gone.
    fn send(&self, kind: &str, mut params: Value) -> bool {
        for (key, value) in [("instance", self.instance), ("run", self.run), ("kind", kind)] { params[key] = json!(value); }
        self.process.request_untracked("run.deliver", params, DELIVERY_WAIT).is_ok()
    }

    /// One event's reads; the host is not held while the run evaluates them. False once there is no more to send.
    fn data(&mut self, input: &InputSpec, reads: &[Read]) -> bool {
        let Some(inner) = self.host() else { return false };
        let params = data_params(&inner, self.process, input, reads, &mut self.refs);
        drop(inner);
        match params {
            Ok(params) => self.send("data", params),
            Err(error) => { self.send("failed", json!({"error": error})); false }
        }
    }
}

/// A processor run's deliveries, in order, one at a time: the next waits for the
/// plugin to have evaluated and committed the previous (v2's follow processor).
/// The source's seal or retirement ends the run; an exact queue overflow fails it.
fn deliver(weak: &Weak<Inner>, instance: &str, run: &str, process: &PluginProcess, source: Source) {
    let mut to = Feeder { weak, process, instance, run, refs: RunRefs::default() };
    let events = match &source.feed {
        Feed::Live(events) => events,
        Feed::Sealed(reads) => { if reads.is_empty() || to.data(&source.input, reads) { to.send("sealed", json!({})); } return; }
    };
    while to.host().is_some() {
        // A run ends after every event it had: with its seal, or with another in its place.
        let (kind, said) = match events.next(FEED_SLICE) {
            Ok(None) => continue,
            Ok(Some(delivery)) => if to.data(&source.input, &delivery.reads) { continue } else { return },
            Err(RuntimeError::Sealed) => ("sealed", json!({})),
            Err(RuntimeError::UnknownGeneration) => ("retired", json!({})),
            Err(error) => ("failed", json!({"error": format!("processor input: {error}")})),
        };
        to.send(kind, said);
        return;
    }
}

/// The events of a run's exact input (`RunContext.next_input`), for as long as it runs: a source that
/// ends (sealed, retired) leaves it waiting for the next run of it, and the run's own timeouts decide
/// (v2 read the signal by name across restarts).
fn feed(weak: &Weak<Inner>, instance: &str, run: &str, process: &PluginProcess, mut input: ExactInput) {
    let mut to = Feeder { weak, process, instance, run, refs: RunRefs::default() };
    let mut last = None;
    while to.host().is_some() {
        match input.step(FEED_SLICE) {
            Ok(Step::Event(delivery)) => {
                // Another run's events are another set of schemas.
                if last.replace(delivery.generation).is_some_and(|last| last != delivery.generation) { to.refs.reset(); }
                if !to.data(input.spec(), &delivery.reads) { return; }
            }
            Ok(Step::Nothing | Step::Over) => {}
            Err(error) => { to.send("failed", json!({"error": format!("input: {error}")})); return; }
        }
    }
}

/// One data delivery as `run.deliver` carries it: `{inputs: {member: read}, anchor}`, the
/// reads naming their schemas and source run records by number, and `schemas` / `run_records`
/// defining those the run has not been sent yet (`refs_reset` first after a new source).
fn data_params(inner: &Inner, process: &PluginProcess, input: &InputSpec, reads: &[Read], refs: &mut RunRefs) -> Result<Value, String> {
    let mut inputs = serde_json::Map::new();
    let mut anchor = None;
    for read in reads {
        let signal = read.key().signal.to_string();
        let member = if input.bundle { signal.rsplit('/').next().unwrap_or(&signal).to_owned() } else { input.name.clone() };
        let mut value = inner.encode_read(process.pid(), read.clone(), Some(&mut *refs)).map_err(|error| error.message)?;
        value["signal"] = json!(signal);
        anchor.get_or_insert(member.clone());
        inputs.insert(member, value);
    }
    let mut params = json!({"inputs": inputs, "anchor": anchor});
    refs.define(&mut params);
    Ok(params)
}

/// What one run's deliveries have sent (PLUGIN_PROTOCOL.md §5): each schema and each source
/// run's record whole once, numbered, and named by its number afterwards, so a delivery
/// carries its values, not every coordinate of its axes or every site of a run record again.
/// A run's deliveries go out one at a time and the run takes them in order, so a number is
/// always defined before a read names it.
#[derive(Default)]
struct RunRefs {
    /// Every schema sent this run: its Arc, its number and the tree it went as.
    schemas: Vec<(Arc<DatasetSchema>, u64, Value)>,
    /// Every source run record sent this run, with its number.
    records: Vec<(Arc<RunRecord>, u64)>,
    /// The definitions the next delivery carries.
    fresh_schemas: serde_json::Map<String, Value>,
    fresh_records: serde_json::Map<String, Value>,
    reset: bool,
    next: u64,
}

impl RunRefs {
    /// The number of `schema`, defined in the next delivery when it is new. Another Arc of
    /// an equal schema is that number when its tree is the very one sent.
    fn reference(&mut self, schema: &Arc<DatasetSchema>) -> u64 {
        if let Some((_, number, _)) = self.schemas.iter().find(|(known, ..)| Arc::ptr_eq(known, schema)) { return *number; }
        let tree = wire::schema_tree(schema);
        if let Some(entry) = self.schemas.iter_mut().find(|(known, _, sent)| **known == **schema && *sent == tree) {
            entry.0 = schema.clone();
            return entry.1;
        }
        self.next += 1;
        self.fresh_schemas.insert(self.next.to_string(), tree.clone());
        self.schemas.push((schema.clone(), self.next, tree));
        self.next
    }

    /// The number of a source run's record, defined in the next delivery when it is new.
    fn record(&mut self, run: &Arc<RunRecord>) -> u64 {
        if let Some(entry) = self.records.iter_mut().find(|(known, _)| Arc::ptr_eq(known, run) || known.metadata == run.metadata) {
            entry.0 = run.clone();
            return entry.1;
        }
        self.next += 1;
        self.fresh_records.insert(self.next.to_string(), run.metadata.clone());
        self.records.push((run.clone(), self.next));
        self.next
    }

    /// A new source: the plugin forgets the table with the next delivery.
    fn reset(&mut self) {
        *self = Self { reset: true, next: self.next, ..Self::default() };
    }

    /// The pending definitions, into a delivery's params.
    fn define(&mut self, params: &mut Value) {
        if std::mem::take(&mut self.reset) { params["refs_reset"] = json!(true); }
        if !self.fresh_schemas.is_empty() { params["schemas"] = Value::Object(std::mem::take(&mut self.fresh_schemas)); }
        if !self.fresh_records.is_empty() { params["run_records"] = Value::Object(std::mem::take(&mut self.fresh_records)); }
    }
}

fn read_loop(weak: Weak<Inner>, process: Arc<PluginProcess>, mut stdout: std::process::ChildStdout) {
    let reason = loop {
        let message = match frame::read(&mut stdout) {
            Ok(Some(message)) => message,
            Ok(None) => break "the plugin process exited".to_owned(),
            Err(error) => break format!("the plugin channel failed: {error}"),
        };
        let Some(inner) = weak.upgrade() else { return };
        let mut lends = Vec::new();
        for name in message["blocks"].as_array().into_iter().flatten().filter_map(Value::as_str) {
            match inner.registry.lend(name, process.pid()) {
                Ok(lend) => lends.push(Arc::new(lend)),
                Err(error) => eprintln!("Plugin {} lent an unusable block: {error}", process.key),
            }
        }
        match message["t"].as_str() {
            Some("res") => {
                if let Some(id) = message["id"].as_u64() { process.resolve(id, Incoming { message, lends }); }
            }
            Some("evt") => inner.plugin_event(&process, message, lends),
            Some("req") => inner.plugin_request(&process, message, lends),
            _ => eprintln!("Plugin {} sent a message without a kind", process.key),
        }
    };
    process.missed_pings.store(0, Ordering::Relaxed);
    if let Some(inner) = weak.upgrade() { inner.process_exited(&process, reason); }
}

/// Health, per process: a ping every second, answered by its main thread whatever
/// its lanes are doing. `MISSED_PINGS` unanswered in a row -- the interpreter itself
/// is stuck -- end the process, and every instance in it fails (each can be opened
/// again). A request overdue past its grace fails only the instance it was for: that
/// instance leaves the process, the others carry on. The ping allowance is long
/// because a Numba compilation holds the GIL for seconds.
const MISSED_PINGS: u64 = 60;

fn watch(weak: Weak<Inner>) {
    loop {
        std::thread::sleep(Duration::from_secs(1));
        let Some(inner) = weak.upgrade() else { return };
        let processes: Vec<_> = inner.processes.lock().unwrap().values().cloned().collect();
        drop(inner);
        for process in processes {
            if process.retiring.load(Ordering::Acquire) || !process.alive.load(Ordering::Acquire) { continue; }
            let overdue = process.overdue(OVERDUE_GRACE);
            // An overdue request of no instance's (the handshake) is the process's own.
            let missed = process.missed_pings.load(Ordering::Relaxed);
            if overdue.iter().any(Option::is_none) || missed >= MISSED_PINGS {
                let why = if missed >= MISSED_PINGS { format!("{missed} pings unanswered") } else { "a request of its own is overdue".to_owned() };
                eprintln!("Plugin {}:{} is unresponsive ({why}); ending it", process.key, process.pid());
                process.kill(&format!("killed: unresponsive ({why})"));
                continue;
            }
            if let Some(inner) = weak.upgrade() {
                for instance in overdue.into_iter().flatten() { inner.unresponsive(&process, &instance); }
                let held = process.release_overdue();
                if !held.is_empty() { inner.end_to_release(&process, &held); continue; }
            }
            if process.ping() { process.missed_pings.store(0, Ordering::Relaxed); }
            else { process.missed_pings.fetch_add(1, Ordering::Relaxed); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_discovery_is_the_hosts_answer_and_is_never_run_again() {
        let missing = std::env::temp_dir().join(format!("zlc-no-python-{}", std::process::id())).join("python.exe");
        let host = PluginHost::new(HostConfig { python: missing, python_path: Vec::new(), packages: vec!["zlc_test_plugins".into()], memory_limit_mib: None },
            Runtime::new(), SafeActions::new(), |_| {}).unwrap();
        let failed = host.catalog().unwrap_err();
        let asked = Instant::now();
        assert_eq!(host.catalog().unwrap_err(), failed);
        assert!(asked.elapsed() < Duration::from_millis(100), "asked again, it answers at once");
        assert!(host.inner.processes.lock().unwrap().is_empty());
        host.shutdown();
    }

    #[test]
    fn local_admission_is_pending_before_the_request_reaches_the_plugin() {
        let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else { return };
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let host = PluginHost::new(HostConfig { python: python.into(),
            python_path: vec![root.join("../../science/src"), root.join("tests/plugins")],
            packages: vec!["zlc_test_plugins".into()], memory_limit_mib: Some(3072),
        }, Runtime::new(), SafeActions::new(), |_| {}).unwrap();
        crate::test_application::install(&host).unwrap();
        host.open("rf", "test.fabric", json!({}), json!({})).unwrap();
        let request = host.admit_local("rf", true).unwrap();
        host.lend_out("rf", Arc::new(|_, _, _| {})).unwrap();
        assert!(host.requests_pending("rf"), "the admitted call has not sent its request yet");
        assert!(host.admit_local("rf", false).is_err());
        assert!(host.lend_out("rf", Arc::new(|_, _, _| {})).is_err(), "duplicate lend cannot replace its owner");
        drop(request);
        assert!(!host.requests_pending("rf"));
        host.take_back("rf");
        host.shutdown();
    }

    #[test]
    fn of_what_is_published_whole_each_time_no_part_is_taken() {
        use zlc_core::schema::{Axis, Coordinates, Domain, ValidityContract, ValueSchema};
        let one = Domain::new(vec![1], vec![], vec![]).unwrap();
        let block = |points: usize| {
            let axis = Axis::new("point".into(), "point".into(), "coordinate".into(), Coordinates::Index { origin: 0, len: points }, None, None, None, None).unwrap();
            let schema = DatasetSchema::new(one.clone(), Domain::dense(vec![points], vec![axis]).unwrap(), one.clone(),
                ValueSchema::new(zlc_core::DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap();
            DataBlock::new(schema, zlc_core::OwnedBuffer::from_vec(vec![0.0; points]).into(), zlc_core::dataset::Validity::Uniform(true), None).unwrap()
        };
        let output = OutputState { signal: "node/out".into(), schema: block(3).schema().clone(), storage: Storage::Snapshot, chunk: None };
        for origin in [None, Some([0, 0])] {
            assert!(matches!(output.input("out", 5, block(3), origin, None), Ok(Input::Dataset { ordinal: Some(5), snapshot, .. }) if snapshot.holes() == 0));
        }
        for (points, origin) in [(1, [0, 0]), (3, [0, 1])] {
            assert!(output.input("out", 5, block(points), Some(origin), None).is_err_and(|error| error.contains("a part of")));
        }
    }

    #[test]
    fn a_run_is_sent_each_schema_once_then_names_it() {
        let tree: Value = serde_json::from_str(r#"{"schema": "zlc_data.DatasetSchema", "repeat_domain": {"schema": "zlc_data.DomainSpec", "shape": [1], "axes": [{"schema": "zlc_data.AxisSpec", "axis_id": "p.s.repeat", "name": "repeat", "role": "repeat", "size": 1, "coordinates": null, "unit": null, "coordinate_frame": null, "index_origin": 0, "coordinate_labels": null}], "axis_codes": [[0]]}, "point_domain": {"schema": "zlc_data.DomainSpec", "shape": [1], "axes": [], "axis_codes": []}, "cell_domain": {"schema": "zlc_data.DomainSpec", "shape": [3], "axes": [{"schema": "zlc_data.AxisSpec", "axis_id": "site", "name": "Site", "role": "site", "size": 3, "coordinates": [1, 2, 3], "unit": null, "coordinate_frame": null, "index_origin": 0, "coordinate_labels": null}], "axis_codes": null}, "value_schema": {"schema": "zlc_data.ValueSchema", "validity_contract": {"mode": "VALUE", "component_axis_ids": []}, "dtype": "<f8", "value_unit": null, "name": "s"}}"#).unwrap();
        let schema = wire::schema_from_tree(&tree).unwrap();
        let mut refs = RunRefs::default();
        let first = refs.reference(&schema);
        let mut params = json!({});
        refs.define(&mut params);
        assert_eq!(params["schemas"][first.to_string()], wire::schema_tree(&schema));
        // Named again, as the same Arc or an equal schema with the same tree: nothing is sent.
        let equal = wire::schema_from_tree(&tree).unwrap();
        assert_eq!((refs.reference(&schema), refs.reference(&equal)), (first, first));
        let mut params = json!({});
        refs.define(&mut params);
        assert_eq!(params, json!({}));
        // A new source: the plugin forgets the table and the schema is sent whole again.
        refs.reset();
        let again = refs.reference(&schema);
        let mut params = json!({});
        refs.define(&mut params);
        assert_eq!((&params["refs_reset"], &params["schemas"][again.to_string()]), (&json!(true), &wire::schema_tree(&schema)));
    }
}
