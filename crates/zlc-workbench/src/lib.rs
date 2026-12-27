//! The application composition: workspace, apparatus and device instances,
//! logic rows and their runs, the board and its layout files
//! (docs/WORKBENCH_COMMANDS.md). One owner turn applies every command and
//! every plugin event; plugin work is asked of [`Plugins`] and completes as an
//! [`Event`]. Scientific data never passes through that owner turn. Domain
//! workers in [`scan`] and [`services`] use immutable core data directly.
pub mod fields;
pub mod types;
pub mod workspace;
mod apparatus;
mod bench;
mod choices;
pub mod diagnostics;
mod layout;
mod logic;
mod outcome;
mod port_restart;

pub mod scan;

pub mod services;

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use zlc_core::control::Origin;
use zlc_core::rows::FORM;

use apparatus::Reread;

pub use bench::SNAPSHOT_WAIT;
pub use choices::viewer_signal_tree;
pub use layout::{INTERVALS, panel_outputs};
pub use port_restart::{PortRestart, REFUSED, SerialFault};
pub use types::{TypeCatalog, TypeDescriptor};
pub use workspace::Workspace;

/// Work the owner turn hands off (prepare off the turn, apply on it): reading or writing a
/// workspace document, an archive. Its result comes back as [`Event::Answered`] for its ticket.
pub type Work = Box<dyn FnOnce() -> Result<Value, String> + Send>;

/// Where handed-off work waits its turn. `Files`: workspace documents, in the order asked (a
/// save never overtakes an earlier one, a read sees every earlier write). `Export`: an archive,
/// which may take long and holds no document back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lane { Files, Export }

/// The plugin host as the workbench drives it (PLUGIN_PROTOCOL; line A).
/// Every call returns at once; completion arrives as an [`Event`].
pub trait Plugins {
    /// The describe result: device and node types, and modules that failed.
    fn catalog(&mut self) -> TypeCatalog;
    /// Open a device instance (`context.simulation` for shared-world types) or a node instance.
    fn open(&mut self, instance: &str, type_id: &str, parameters: &Value, context: &Value);
    fn close(&mut self, instance: &str);
    /// A pure draft query answered by the node's own process (`declare_outputs`, `admit_source`, ...):
    /// its code's answer, or failure, completes as [`Event::Answered`]; a query its code did not
    /// answer (refused, expired, timed out, lost, cancelled, or its instance no longer held by the
    /// plugin host) as [`Event::Unanswered`].
    fn query(&mut self, instance: &str, ticket: u64, name: &str, args: &Value);
    /// A standard device op (`fields`, `values`, `tune`, `snapshot`) on an open instance. `snapshot`
    /// is answered within [`SNAPSHOT_WAIT`]: a device that has not answered by then is answered as
    /// not answering (the acquisition record waits for it), and its late answer is dropped.
    fn call(&mut self, instance: &str, ticket: u64, op: &str, params: &Value);
    fn start(&mut self, run: &RunSpec);
    fn rename(&mut self, _instance: &str, _name: &str) {}
    /// A processor follows `run`'s source from now on, until `unfollow`: the plugin host itself runs it, as `run`
    /// says, on every run of that source, the one that stands now first, and reports each ([`Event::Followed`], by
    /// the order numbered here). It takes the place of the order it had; the run it is in is asked to stop.
    fn follow(&mut self, run: &RunSpec) -> Result<u64, String>;
    /// It follows nothing any more; the run it is in is asked to stop.
    fn unfollow(&mut self, instance: &str);
    /// The run `hosted` that the plugin host began of `instance` is the workbench's `run`.
    fn adopt(&mut self, run: &str, instance: &str, hosted: &str);
    fn stop(&mut self, run: &str);
    /// The operator's answer to a run's request; `None` cancels it (the run stops).
    fn answer(&mut self, run: &str, request: &str, response: Option<&Value>);
    /// The reply to a run's `RunAcquire`: at the child's ready or terminal.
    fn acquired(&mut self, run: &str, ticket: u64, result: Result<Value, String>);
    /// Install the core's acquisition record before answering the run's waiting request.
    fn recorded(&mut self, run: &str, ticket: u64, result: Result<Value, String>) { self.acquired(run, ticket, result); }
    /// A device type's hardware scan, no instance opened: `{found: [{instance_id, role, parameters, note?}], notes}`.
    /// `excluded`: the physical resources bound now (`serial:COM3`), which the scan touches none of.
    fn discover(&mut self, ticket: u64, type_id: &str, excluded: &[String]);
    /// What a row of a resolvable type leaves blank, found before it opens (no instance opened):
    /// `{parameters: {name: value}, note}`. `excluded` as a scan's, less the row's own.
    fn resolve(&mut self, ticket: u64, instance: &str, type_id: &str, parameters: &Value, excluded: &[String]);
    /// Device types whose scan missed its deadline and is still answering (v2 `_scan_pending`).
    fn scanning(&self) -> Vec<String> { Vec::new() }
    /// The plugin types are still being discovered (the catalogue is not in yet).
    fn discovering(&self) -> bool { false }
    /// Offer an open device to another bench computer (Remote on) or take it back.
    fn publish(&mut self, ticket: u64, instance: &str, role: &str, published: bool);
    /// Do `work` off the owner turn on `lane`; its result is answered as `ticket`.
    fn work(&mut self, ticket: u64, lane: Lane, work: Work);
    /// Restart the device node that owns serial port `port` on this computer (Windows asks the
    /// operator to allow it), off the owner turn and within a deadline: answered as `ticket` with
    /// a [`PortRestart`].
    fn restart_port(&mut self, ticket: u64, port: &str);
}

/// The working point's word for how long a device's own open took (ms), as its opener timed it
/// around the open alone (a plugin's, a link's, a native board's): put there by the opener
/// ([`with_open_time`]) and taken out again into the session's `device_opened` line.
pub const OPEN_MS: &str = "open_ms";

/// Where a working point says why its device's instrument is not there, when it is not at the open
/// (a device another computer publishes); taken out of it: the row says it from then on.
pub const AWAY: &str = "away";

/// `working_point` with how long the open that answered it took ([`OPEN_MS`]).
pub fn with_open_time(mut working_point: Value, took: std::time::Duration) -> Value {
    if let Value::Object(fields) = &mut working_point { fields.insert(OPEN_MS.into(), json!(took.as_secs_f64() * 1e3)); }
    working_point
}

/// Facts the plugin host reports.
#[derive(Clone, Debug)]
pub enum Event {
    /// Lifecycle work is ordered by its host, but its reply can already be in
    /// the UI queue when a newer Open/Close supersedes it. Check at consumption.
    Lifecycle { current: std::sync::Arc<std::sync::atomic::AtomicU64>, revision: u64, event: Box<Event> },
    /// A device's working point carries how long its own open took ([`with_open_time`]).
    Opened { instance: String, working_point: Value },
    Failed { instance: String, error: String },
    /// Closed through no fault of its own: its plugin process was ended to release another instance
    /// that did not answer. It fails, and opens again as it was opened.
    Displaced { instance: String, error: String },
    Closed { instance: String, error: Option<String> },
    /// An open device's instrument stopped answering (`error`, at `call`), or did not open again at the
    /// operator's Reconnect (`call` "reconnect"): nothing reaches it until one does.
    Disconnected { instance: String, call: String, error: String },
    /// It is connected again: `changed`, its settings that are not what they were.
    Reconnected { instance: String, changed: Vec<String> },
    /// `event`, the outcome of an open or a resolve of `instance` on this computer, with each serial
    /// port that would not open on its way (PLUGIN_PROTOCOL §7 `serial_faults`; [`Event::met_serial_faults`]).
    SerialFaults { instance: String, faults: Vec<SerialFault>, event: Box<Event> },
    /// What an open device states of itself changed (its trigger lanes, what it holds): the drafts
    /// that name devices are checked again.
    Facts { instance: String, facts: Value },
    Answered { ticket: u64, result: Result<Value, String> },
    /// A query its plugin's code did not answer: refused before it ran (a full queue, an instance
    /// still releasing), expired or timed out, its channel lost or closing, or its instance no
    /// longer held by the plugin host. A draft query or a region's asks again later; any other
    /// asker takes it as the failure it is.
    Unanswered { ticket: u64, error: String },
    Log { instance: String, line: String },
    RunStarted { run: String },
    /// The plugin host began the run `hosted` of a processor that follows its source, by `order`: on a run its source began.
    Followed { instance: String, order: u64, hosted: String },
    /// A Task's run directory was made (with its `start.json`) by the start, off the owner turn.
    RunDirectory { run: String, directory: PathBuf },
    RunReady { run: String },
    RunProgress { run: String, message: String, current: Option<u64>, total: Option<u64> },
    RunRequest { run: String, request: Value },
    RunArtifact { run: String, artifact: Value },
    RunAcquire { run: String, ticket: u64, node: String, completion: String },
    RunSnapshot { run: String, ticket: u64, wait: bool },
    /// `outcome`: completed, stopped or failed.
    RunFinished { run: String, outcome: String, error: Option<Value>, generation: Option<String> },
}

impl Event {
    /// The fact as the journal keeps it: which, of what, and its outcome; never a payload.
    fn journal(&self) -> Value {
        let failed = |result: &Result<Value, String>| result.as_ref().err().cloned();
        match self {
            Event::Lifecycle { revision, event, .. } => { let mut inner = event.journal(); inner["lifecycle_revision"] = json!(revision); inner }
            Event::Opened { instance, .. } => json!({"fact": "opened", "instance": instance}),
            Event::Failed { instance, error } => json!({"fact": "failed", "instance": instance, "error": error}),
            Event::Displaced { instance, error } => json!({"fact": "displaced", "instance": instance, "error": error}),
            Event::Closed { instance, error } => json!({"fact": "closed", "instance": instance, "error": error}),
            // What the workbench then says of them has their facts (`device_disconnected`, `device_reconnected`).
            Event::Disconnected { instance, .. } => json!({"fact": "disconnected", "instance": instance}),
            Event::Reconnected { instance, .. } => json!({"fact": "reconnected", "instance": instance}),
            Event::SerialFaults { instance, faults, event } => {
                let mut inner = event.journal();
                inner["serial_faults"] = json!(faults);
                inner["serial_faults_of"] = json!(instance);
                inner
            }
            Event::Facts { instance, facts } => json!({"fact": "device_facts", "instance": instance, "facts": facts}),
            Event::Answered { ticket, result } => json!({"fact": "answered", "ticket": ticket, "error": failed(result)}),
            Event::Unanswered { ticket, error } => json!({"fact": "answered", "ticket": ticket, "error": error}),
            Event::Log { instance, line } => json!({"fact": "log", "instance": instance, "line": line}),
            Event::RunStarted { run } => json!({"fact": "run_started", "run": run}),
            Event::Followed { instance, order, hosted } => json!({"fact": "followed", "instance": instance, "order": order, "hosted": hosted}),
            Event::RunDirectory { run, directory } => json!({"fact": "run_directory", "run": run, "directory": directory}),
            Event::RunReady { run } => json!({"fact": "run_ready", "run": run}),
            Event::RunProgress { run, message, current, total } => json!({"fact": "run_progress", "run": run, "message": message, "current": current, "total": total}),
            Event::RunRequest { run, request } => json!({"fact": "run_request", "run": run, "kind": request.get("kind")}),
            Event::RunArtifact { run, .. } => json!({"fact": "run_artifact", "run": run}),
            Event::RunAcquire { run, ticket, node, completion } => json!({"fact": "run_acquire", "run": run, "ticket": ticket, "node": node, "completion": completion}),
            Event::RunSnapshot { run, ticket, wait } => json!({"fact": "run_snapshot", "run": run, "ticket": ticket, "wait": wait}),
            Event::RunFinished { run, outcome, error, generation } => json!({"fact": "run_finished", "run": run, "outcome": outcome, "error": error, "generation": generation}),
        }
    }
}

/// What a node run is started with.
#[derive(Clone, Debug)]
pub struct RunSpec {
    pub prepared: Option<String>,
    pub node_name: String,
    pub run: String,
    pub node_id: String,
    /// The node's plugin instance (`zlc_core::control::node_instance`).
    pub instance: String,
    pub type_id: String,
    /// Enabled authoring values only.
    pub values: Map<String, Value>,
    pub source_signal: String,
    /// Requirement argument -> device instance id.
    pub devices: BTreeMap<String, String>,
    pub device_labels: BTreeMap<String, String>,
    /// Device instance id -> the units its apparatus entry keeps (field -> spelling): its proxy reads,
    /// records and scans those fields in them.
    pub device_units: BTreeMap<String, BTreeMap<String, String>>,
    /// The arguments whose device the run shares (a scan's device axis: its fields protected, not the device).
    pub shared: std::collections::BTreeSet<String>,
    /// The arguments whose device the run only reads: no claim is taken for them.
    pub reads: std::collections::BTreeSet<String>,
    pub artifacts: Map<String, Value>,
    /// Workspace resources by build argument, resolved (a pulse: its description).
    pub resources: Map<String, Value>,
    /// A Task's run directory, made by the start off the owner turn.
    pub folder: Option<workspace::RunFolder>,
    /// Output name -> the signal the run publishes it as.
    pub outputs: BTreeMap<String, String>,
    pub origin: String,
    pub record_devices: bool,
}

/// A Runtime signal as the board sees it.
#[derive(Clone, Debug)]
/// `shape`: the axis sizes of its three domains, as v2 titles show them (`(20) × (3 × 10) × (35)`).
/// `owner`: its generation's owner, the one atomic producer that publishes it (a panel's ROI and fit are two).
pub struct SignalInfo { pub name: String, pub generation: String, pub owner: String, pub published: bool, pub sealed: bool, pub shape: String }

/// One panel's content, from the application's accepted state.
#[derive(Clone, Debug)]
/// `outputs`: what it can publish, (name, label): its region's catalogue and its fit's parameters.
pub struct PanelContent { pub panel: String, pub signal: String, pub kind: String, pub window: u64, pub target: Value, pub outputs: Vec<(String, String)> }

/// What the plotting owner says of one plot kind. The workbench keeps no table of kinds:
/// `board`: a board may add a panel of it; `default_window`: how many recent shots a new
/// panel of it reads; `overlay`: a panel of it is drawn with a judgement its operator chooses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlotKindFacts { pub board: bool, pub default_window: u64, pub overlay: bool }

/// What the application provides: signals and the panels it shows.
pub trait Host {
    /// The plotting owner's facts of `kind`; None for a name it has no kind of.
    fn plot_kind(&self, kind: &str) -> Option<PlotKindFacts>;
    fn signals(&self) -> Vec<SignalInfo>;
    fn panels(&self) -> Vec<PanelContent>;
    /// Panel ids the application will use for the next panels it adds.
    fn reserve_panel_ids(&mut self, count: usize) -> Vec<String>;
    /// Show a panel under a reserved (or freshly minted, when `panel` is empty) id; returns the id.
    fn add_panel(&mut self, panel: &str, signal: &str, kind: &str, window: u64, target: Value) -> Result<String, String>;
    fn close_panel(&mut self, panel: &str);
    /// Whether what stands of a signal is the last of it until something begins anew (`Runtime::settled`): asked by a
    /// document's workbench (`Workbench::document`), whose runs are of what stands.
    fn settled(&self, _signal: &str) -> bool { true }
    /// A signal's dataset schema as `zlc_data.codec` trees: its run's, and its latest
    /// event's (null before one); None while the Runtime has no such signal.
    fn schemas(&self, _signal: &str) -> Option<(Value, Value)> { None }
    /// What the application adds to a diagnostics archive beside the journal and the board: the data it
    /// keeps of recent publications, taken now and encoded as archive members (name, bytes) by whoever
    /// writes the archive, off the owner turn.
    fn diagnostic_data(&self) -> DiagnosticData { Box::new(Vec::new) }
    /// Keep recent data within `mib` MiB from now on (0: none).
    fn keep_recent_data(&mut self, _mib: u64) {}
}

/// Recent data taken for an archive, encoded when called.
pub type DiagnosticData = Box<dyn FnOnce() -> Vec<(String, Vec<u8>)> + Send>;

/// What an answered ticket was for.
#[derive(Clone, Debug)]
pub(crate) enum Ticket {
    Prepare { node: String, frozen: logic::Frozen, origin: String, acquisition: Option<(String, u64, String)> },
    Discard,
    /// One of a node's questions of its kind `name` (`logic::Ask`): what it asked is its flight's.
    Query { node: String, name: String },
    Estimate { node: String, request: u64 },
    Fields { device: String, request: Option<u64> },
    /// The fields of a held device nobody had read, for the `tune` (its command's parameters) they decide.
    FieldsToTune { device: String, tune: Value, request: u64 },
    /// One field's Apply, `unit` the one its value is in (None: its own).
    Tune { device: String, field: String, unit: Option<String>, request: u64 },
    /// The operator's Reconnect of a device.
    Reconnect { device: String, request: u64 },
    Command { request: u64 },
    Discover { type_id: String },
    /// A row's resolve before it opens.
    Resolve { device: String },
    Publish { device: String, published: bool, request: u64 },
    /// A panel's region asked its producer what it sets (`selection_patch`).
    Selection { node: String, panel: String, selection: Value },
    /// One device's settings for an acquisition observation in flight.
    Snapshot { run: String, device: String },
    /// An apparatus file read for `load_apparatus` (`request`), or again once discovery answered (None).
    ApparatusRead { path: PathBuf, request: Option<u64> },
    /// The apparatus written as `tree`.
    ApparatusSaved { path: PathBuf, tree: Value, request: u64 },
    /// A layout file read, to load (`stop_running`) or only to read.
    LayoutRead { path: PathBuf, request: u64, load: Option<bool> },
    /// The board written as `document`.
    LayoutSaved { document: Value, request: u64 },
    /// A diagnostics archive written.
    Diagnostics { request: u64 },
    /// A Task run's `run.json` written.
    RunRecord { run: String, record: Value },
    /// Recipes read: listed, or one run (`run`: whether it starts, and who asked).
    Recipes { request: u64, run: Option<(bool, String)> },
    /// The files a draft names, read (`key`: the selections read); for a Start when `start`.
    DraftFiles { node: String, key: Value, start: bool },
    /// The device node owning a serial port a row met refused, restarted (`restart_serial_port`).
    Restart { device: String, port: String, request: u64 },
}

impl Ticket {
    /// The node whose plugin answers it as a query (a draft query, a region's, its preparation, an
    /// estimate): a failure of one its code did not answer comes back as `Event::Unanswered`. (A
    /// discard is a call, whose failures all come back as answers; nothing waits for its reply.)
    fn node(&self) -> Option<&str> {
        match self {
            Ticket::Prepare { node, .. } | Ticket::Query { node, .. } | Ticket::Estimate { node, .. } | Ticket::Selection { node, .. } => Some(node),
            _ => None,
        }
    }
}

pub struct Workbench {
    pub(crate) plugins: Box<dyn Plugins>,
    pub(crate) catalog: TypeCatalog,
    pub(crate) workspace: Workspace,
    pub(crate) apparatus: apparatus::Apparatus,
    pub(crate) devices: BTreeMap<String, apparatus::Live>,
    pub(crate) nodes: Vec<logic::Node>,
    pub(crate) runs: Vec<logic::Run>,
    /// Run identities outlive node removal and board replacement.
    pub(crate) run_sequences: BTreeMap<String, u64>,
    pub(crate) board: layout::Board,
    pub(crate) notes: Vec<String>,
    /// The Device Manager's one line of what just happened (v2 DeviceManagerPresenter._report):
    /// text and its status word.
    pub(crate) report: (String, &'static str),
    /// An Init, Apply, Close or shut down whose devices are still opening or
    /// closing: its line is said when the last one settles.
    pub(crate) settling: Option<apparatus::Settling>,
    /// When the Apply or Close under way began (its wait for the runs it stops is bounded).
    pub(crate) settling_since: Option<std::time::Instant>,
    /// The Task Console's one line of what just happened (v2 ConsolePresenter._report):
    /// "selectors disabled", "added <node>", "<node> started" (then "is stopping" and how the run
    /// ended, while it is still the line: `run_said`), "board cleared", ...
    /// Said when it happens, never re-derived per state push.
    pub(crate) console_report: (String, &'static str),
    /// What the line last said of the notes and of the running Task (v2 `_shown_task_status`):
    /// each is said again only when it changes.
    pub(crate) notes_said: Vec<String>,
    pub(crate) task_said: Option<(String, String)>,
    /// A panel's own line (v2 update_panel_state: "<panel> is preparing <signal>", or that its
    /// signal has not published): the panel, and the line, which goes once that panel has drawn.
    pub(crate) panel_said: Option<(String, (String, &'static str))>,
    /// A run's own line (`logic::follow_run_line`): the run, and the line last said of it, which
    /// follows the run while it is still the line shown.
    pub(crate) run_said: Option<(String, (String, &'static str))>,
    pub(crate) tickets: BTreeMap<u64, Ticket>,
    pub(crate) next_ticket: u64,
    pub(crate) replies: Vec<(u64, Result<Value, String>)>,
    /// The replies owed to clients whose command's work goes on, each by its request.
    pub(crate) owed: BTreeMap<u64, outcome::Owed>,
    pub(crate) logs: BTreeMap<String, VecDeque<String>>,
    /// How often each device instance has been opened in this process (or refused before it could
    /// be): every device seen this session, and whether an open is a retry.
    pub(crate) device_opens: BTreeMap<String, u64>,
    /// The simulation settings the live simulated instances were opened with.
    pub(crate) applied_simulation: Option<Map<String, Value>>,
    /// A hardware scan in flight.
    pub(crate) scan: Option<apparatus::Scan>,
    /// The resolve in flight (one at a time: two never probe at once): its ticket and its row,
    /// None once that row stopped waiting (its answer is then only awaited, and dropped).
    pub(crate) resolution: Option<(u64, Option<String>)>,
    /// What this Init's or Apply's resolves found, said on its line once it settles.
    pub(crate) found: Vec<String>,
    /// The restart of a serial port's device node under way (`restart_serial_port`).
    pub(crate) restarting: Option<port_restart::Restarting>,
    /// Each node's source bundle as its queries were last told it (`bundle`).
    pub(crate) bundles: BTreeMap<String, logic::SourceBundle>,
    /// A draft names a source its bundle was not built for: its bundle readers ask once the
    /// command or event that changed it is done and the host can build that bundle.
    pub(crate) bundles_stale: bool,
    /// v2 `selection_restore`: (node, draft field) -> the panel whose region set it last, and
    /// the node's own value from before any region wrote it -- what removing that region (or
    /// closing its panel) gives back. Only the operator's own edit of the field (`edit_node`,
    /// Revert) replaces it: the edit releases the entry, its value being the node's own from
    /// then on. A run start does not, nor another region's write.
    pub(crate) selection_restore: BTreeMap<(String, String), (String, Value)>,
    /// The region each panel last told its producer (a new read of the same region tells nothing).
    pub(crate) routed_selections: BTreeMap<String, Value>,
    /// Devices driven from outside the workbench, by whom (the Pulse Editor playing on the session's sequencer).
    pub(crate) device_users: DeviceUsers,
    /// A processor follows its source across its runs (the apparatus's); a Figure Viewer's data has no next run.
    pub(crate) follows_sources: bool,
    /// The documents the application holds or used beside the board's, for a diagnostics archive.
    pub(crate) diagnostic_documents: Option<diagnostics::DiagnosticDocuments>,
}

/// v2 DeviceUseCoordinator's other owners: each device driven from outside the workbench, by
/// whom. Its driver writes it as it takes and leaves the device; a start that claims one is refused.
pub type DeviceUsers = std::sync::Arc<std::sync::Mutex<BTreeMap<String, String>>>;

/// Every command the workbench answers (the catalogue's workbench part).
pub const COMMANDS: &[&str] = &[
    "list_plugins", "get_device_log", "estimate_node", "list_runs", "get_run", "read_layout", "list_recipes",
    "add_device", "remove_device", "edit_device", "edit_simulation", "use_template", "discover_devices", "add_discovered",
    "load_apparatus", "save_apparatus", "apply_devices", "close_device", "reconnect_device", "shut_down_devices", "restart_serial_port",
    "read_device", "tune_device", "device_query", "device_command", "accept_device_risk", "publish_device",
    "add_node", "rename_node", "edit_node", "check_node", "revert_node", "start_node", "stop_node", "remove_node", "answer_request",
    "order_panels", "rename_panel", "set_panel_interval", "set_panel_overlay", "publish_panel_outputs", "set_board",
    "save_layout", "load_layout", "clear_board", "run_recipe", "export_diagnostics", "set_diagnostics",
];

/// The most lines an instance's log keeps (its newest), as its Log window shows them.
pub(crate) const LOG_LINES: usize = 2000;

/// Commands that leave the result to a later plugin event.
const DEFERRED: &[&str] = &["estimate_node", "read_device", "tune_device", "device_query", "device_command", "reconnect_device", "discover_devices", "publish_device", "restart_serial_port",
    "read_layout", "load_layout", "save_layout", "load_apparatus", "save_apparatus", "export_diagnostics", "list_recipes", "run_recipe"];

pub(crate) fn text<'a>(params: &'a Value, name: &str) -> Result<&'a str, String> {
    params[name].as_str().ok_or_else(|| format!("{name} is required"))
}

impl Workbench {
    pub fn new(root: &Path, plugins: Box<dyn Plugins>) -> Result<Self, String> {
        let mut workbench = Self::document(root, plugins)?;
        workbench.follows_sources = true;
        let path = workbench.workspace.apparatus();
        // Read here, before the window's loop runs; later reads are handed off.
        if path.is_file() {
            let read = workspace::read_strict(&path, &apparatus::what(&path));
            if let Err(error) = workbench.apparatus_read(&path, read) { workbench.notes.push(error); }
        } else {
            // v2 DeviceManagerPresenter.load on a workspace without one.
            workbench.report = (format!("no apparatus at {} yet; add devices and save", apparatus::file_name(&path)), "task");
        }
        workbench.say_new_notes();
        Ok(workbench)
    }

    /// A workbench of logic nodes alone, no apparatus read: a Figure Viewer's, over the data it holds.
    pub fn document(root: &Path, mut plugins: Box<dyn Plugins>) -> Result<Self, String> {
        let workspace = Workspace::new(root)?;
        let catalog = plugins.catalog();
        Ok(Self { plugins, catalog, apparatus: apparatus::Apparatus::empty(workspace.apparatus()), workspace,
            devices: BTreeMap::new(), nodes: Vec::new(), runs: Vec::new(), run_sequences: BTreeMap::new(), board: layout::Board::default(), notes: Vec::new(),
            report: (String::new(), "idle"), settling: None, settling_since: None,
            // v2 set_deriving(False) when the console is built.
            console_report: ("selectors disabled".into(), "task"), notes_said: Vec::new(), task_said: None, panel_said: None, run_said: None,
            tickets: BTreeMap::new(), next_ticket: 1, replies: Vec::new(), owed: BTreeMap::new(), logs: BTreeMap::new(), device_opens: BTreeMap::new(), applied_simulation: None, scan: None,
            resolution: None, found: Vec::new(), restarting: None, bundles: BTreeMap::new(), bundles_stale: false,
            selection_restore: BTreeMap::new(), routed_selections: BTreeMap::new(), device_users: DeviceUsers::default(), follows_sources: false,
            diagnostic_documents: None })
    }

    pub fn handles(name: &str) -> bool { COMMANDS.contains(&name) }

    /// The plugin host finished discovery: read its types, and the apparatus
    /// file again if nothing has been applied or edited since it was read;
    /// else the draft is checked against them. An apparatus read before
    /// discovery answered says nothing about which types are installed.
    pub fn refresh_catalog(&mut self) {
        self.catalog = self.plugins.catalog();
        if self.apparatus_rereadable() { self.read_apparatus_file(&self.apparatus.path.clone(), None); }
        else { self.draft_checked(); }
    }
    pub fn workspace(&self) -> &Workspace { &self.workspace }
    pub fn catalog(&self) -> &TypeCatalog { &self.catalog }
    /// The file dialog a window command without a path asks (v2 ask_open_path / ask_save_path):
    /// its caption, its v2 filter, whether it saves, where it starts -- a folder, or the file a
    /// save proposes -- and its kind's own folder ([`workspace::dialog_start`]). Devices@ starts at
    /// the apparatus being edited (v2), the Task Console at its open layout, else in the
    /// workspace's layouts (v2's day folder was shared with screenshots and runs, and a new one each day).
    pub fn file_dialog(&self, action: &str) -> Option<(&'static str, &'static str, bool, PathBuf, PathBuf)> {
        const APPARATUS: &str = "Apparatus (*.json);;All files (*)";
        const LAYOUTS: &str = "Layouts (*.json)";
        let folder = |path: &Path| path.parent().map(Path::to_path_buf).unwrap_or_default();
        let (root, layouts) = (self.workspace.root.clone(), self.workspace.layouts());
        Some(match action {
            "load_apparatus" => ("Open apparatus", APPARATUS, false, folder(&self.apparatus.path), root),
            "save_apparatus" => ("Save apparatus as", APPARATUS, true, self.apparatus.path.clone(), root),
            "load_layout" => ("Open TaskConsole layout", LAYOUTS, false, self.board.path.as_deref().map_or_else(|| layouts.clone(), folder), layouts),
            "save_layout" => ("Save TaskConsole layout", LAYOUTS, true, self.board.path.clone().unwrap_or_else(|| layouts.join("layout.json")), layouts),
            _ => return None,
        })
    }
    /// Workspace resources of `contract_prefix...` resolve through `resolver` (the application knows the formats).
    pub fn add_resource_resolver(&mut self, contract_prefix: &str, resolver: workspace::Resolver) { self.workspace.add_resolver(contract_prefix, resolver); }
    /// The files a workspace resource of `contract_prefix...` names are found by `names` (its format's own reader).
    pub fn add_resource_names(&mut self, contract_prefix: &str, names: workspace::Names) { self.workspace.add_names(contract_prefix, names); }
    /// What a diagnostics archive carries beside the board's documents (the pulse host's).
    pub fn set_diagnostic_documents(&mut self, documents: diagnostics::DiagnosticDocuments) { self.diagnostic_documents = Some(documents); }

    pub(crate) fn ticket(&mut self, ticket: Ticket) -> u64 {
        let id = self.next_ticket;
        self.next_ticket += 1;
        self.tickets.insert(id, ticket);
        id
    }

    /// Apply one validated command. Its reply is queued for
    /// [`Workbench::take_replies`] under `request`, now or when the plugin answers; a client's, when what the command
    /// set going has come out (`outcome`).
    pub fn apply(&mut self, name: &str, params: &Value, origin: &Origin, request: u64, host: &mut dyn Host) {
        if !origin.is_operator() { self.owe(name, params, request); }
        let result = self.dispatch(name, params, origin, request, host);
        if let Err(error) = &result { zlc_core::journal::note("workbench", "refused", json!({"name": name, "request": request, "error": error})); }
        match result {
            Ok(None) if DEFERRED.contains(&name) => {}
            Ok(reply) => self.replies.push((request, Ok(reply.unwrap_or_else(|| json!({}))))),
            Err(error) => self.replies.push((request, Err(error))),
        }
        self.proceed(host);
    }

    /// What waited for something a command or an event may have settled goes on: a board for the runs it replaces, a
    /// start for its devices, its chain and its node's last run, a recipe for the node it started last.
    fn proceed(&mut self, host: &mut dyn Host) {
        self.commit_board(host, true);
        self.refresh_stale_bundles(host);
        self.launch_pending(host);
        self.poll_recipe(host);
        self.tell_outcomes(std::time::Instant::now(), host);
        self.sync_console_report(host);
    }

    /// Replies ready to send: (request, result).
    pub fn take_replies(&mut self) -> Vec<(u64, Result<Value, String>)> { std::mem::take(&mut self.replies) }

    fn dispatch(&mut self, name: &str, params: &Value, origin: &Origin, request: u64, host: &mut dyn Host) -> Result<Option<Value>, String> {
        // What a successful console command says on the status strip, worded as v2's presenter did
        // (a start says its line when the run starts, a remove when the node is gone: logic.rs; a
        // board replaced when it is: layout.rs).
        let node_name = |workbench: &Self| params["node"].as_str().and_then(|id| workbench.node(id)).map(|node| node.name.clone());
        let renamed = (name == "rename_node").then(|| node_name(self)).flatten();
        let result = self.dispatch_command(name, params, origin, request, host);
        if let Ok(answer) = &result {
            let line = match name {
                "add_node" => answer.as_ref().and_then(|answer| answer["node"].as_str()).and_then(|id| self.node(id)).map(|node| (format!("added {}", node.name), "task")),
                "rename_node" => renamed.zip(node_name(self)).filter(|(before, after)| before != after).map(|(before, after)| (format!("renamed {before} to {after}"), "task")),
                "set_board" => params["selectors"].as_bool().map(|on| ((if on { "selectors enabled" } else { "selectors disabled" }).to_owned(), "task")),
                _ => None,
            };
            if let Some(line) = line { self.console_report = line; }
        }
        result
    }

    /// The desktop's own console commands (a blank panel added) say their line here too.
    pub fn console_note(&mut self, text: String) { self.console_report = (text, "task"); }
    pub fn console_warning(&mut self, text: String) { self.console_report = (text, "warning"); }
    /// A panel's own line of what it is waiting for (`task`: its signal is being prepared; `warning`:
    /// its signal has not published): it stands until that panel has drawn (`panels_drawn`) or closed.
    pub fn console_panel_note(&mut self, panel: &str, text: String, severity: &'static str) {
        self.console_report = (text, severity);
        self.panel_said = Some((panel.to_owned(), self.console_report.clone()));
    }
    /// Panels have drawn: a line still saying what one of them was waiting for is no longer true.
    pub fn panels_drawn<'a>(&mut self, drawn: impl IntoIterator<Item = &'a str>) {
        let Some((panel, _)) = &self.panel_said else { return };
        if drawn.into_iter().any(|drawn| drawn == panel) { self.panel_line_over(); }
    }
    fn panel_line_over(&mut self) {
        // Only the line it set: a later line (a run started meanwhile) stays.
        if self.panel_said.take().is_some_and(|(_, line)| line == self.console_report) { self.console_report = (String::new(), "idle"); }
    }

    fn dispatch_command(&mut self, name: &str, params: &Value, origin: &Origin, request: u64, host: &mut dyn Host) -> Result<Option<Value>, String> {
        let origin_text = match origin { Origin::Operator => "operator".to_owned(), Origin::Remote(client) => client.clone() };
        match name {
            "list_plugins" => self.list_plugins(params["type_id"].as_str()).map(Some),
            "get_device_log" => {
                let device = text(params, "device")?;
                let lines = params["lines"].as_u64().unwrap_or(100).min(LOG_LINES as u64) as usize;
                Ok(Some(json!({"device": device, "lines": self.device_log(device, lines)})))
            }
            "estimate_node" => self.estimate_node(text(params, "node")?, request).map(|()| None),
            "list_runs" => Ok(Some(json!({"runs": self.list_runs(params["node"].as_str()).take(params["limit"].as_u64().map_or(usize::MAX, |limit| limit as usize))
                .map(|run| zlc_core::rows::line(&run, &["/run", "/state", "/started_at", "/ended_at", "/error/message"])).collect::<Vec<_>>()}))),
            "get_run" => self.get_run(text(params, "run")?).map(Some),
            "read_layout" => { let path = self.workspace.resolve(text(params, "path")?); self.read_layout_file(&path, request, None); Ok(None) }
            "list_recipes" => { self.read_recipes(params["name"].as_str(), None, None, request); Ok(None) }
            "add_device" => self.add_device(params).map(Some),
            "remove_device" => self.remove_device(text(params, "device")?).map(Some),
            "edit_device" => self.edit_device(params).map(Some),
            "edit_simulation" => self.edit_simulation(&params["values"]).map(Some),
            "use_template" => self.use_template(text(params, "template")?).map(Some),
            "discover_devices" => self.discover_devices(request),
            "add_discovered" => self.add_discovered(text(params, "instance_id")?).map(Some),
            "load_apparatus" => { let path = self.workspace.resolve(text(params, "path")?); self.read_apparatus_file(&path, Some(request)); Ok(None) }
            "save_apparatus" => {
                let path = self.workspace.resolve(text(params, "path")?);
                self.save_apparatus(&path, params["replace_unread"].as_bool().unwrap_or(false), request).map(|()| None)
            }
            "apply_devices" => self.apply_devices(host).map(Some),
            "close_device" => self.close_device(text(params, "device")?, host).map(Some),
            "reconnect_device" => self.reconnect_device(text(params, "device")?, request).map(|()| None),
            "shut_down_devices" => self.shut_down_devices(host).map(Some),
            "restart_serial_port" => self.restart_serial_port(text(params, "device")?, text(params, "port")?, request).map(|()| None),
            "read_device" => {
                let reread = if params["reread"] == false { Reread::No } else if params["unasked"] == true { Reread::Unasked } else { Reread::Whole };
                self.read_device(text(params, "device")?, params["units"].as_object(), params["keep"] == true, reread, Some(request)).map(|()| None)
            }
            "tune_device" => self.tune_device(params, request).map(|()| None),
            "device_query" | "device_command" => self.device_command(params, name == "device_query", request),
            "accept_device_risk" => self.accept_device_risk(text(params, "device")?, params["accepted"].as_bool().unwrap_or(false)).map(Some),
            "publish_device" => self.publish_device(text(params, "device")?, params["published"].as_bool().ok_or("published is required")?, request).map(|()| None),
            "add_node" => self.add_node(params, host).map(Some),
            "rename_node" => self.rename_node(text(params, "node")?, text(params, "name")?, &host.signals()).map(Some),
            "edit_node" => self.edit_node(params, host).map(Some),
            "check_node" => self.check_node(text(params, "node")?, host).map(Some),
            "revert_node" => self.revert_node(text(params, "node")?, host).map(Some),
            "start_node" => self.start_node(text(params, "node")?, params["expected_draft_revision"].as_u64(), &origin_text, None, host).map(Some),
            "stop_node" => self.stop_node(text(params, "node")?, host).map(Some),
            "remove_node" => self.remove_node(text(params, "node")?, host).map(Some),
            "answer_request" => self.answer_request(text(params, "node")?, text(params, "request")?, &params["response"], matches!(origin, Origin::Operator), host).map(Some),
            "order_panels" => self.order_panels(params["order"].as_array().ok_or("order is required")?, host).map(Some),
            "rename_panel" => self.rename_panel(text(params, "panel")?, params["title"].as_str()).map(Some),
            "set_panel_interval" => self.set_panel_interval(text(params, "panel")?, params["interval_ms"].as_u64().ok_or("interval_ms is required")?).map(Some),
            "set_panel_overlay" => self.set_panel_overlay(text(params, "panel")?, params["signal"].as_str().unwrap_or(""), host).map(Some),
            "publish_panel_outputs" => self.publish_panel_outputs(text(params, "panel")?, &params["outputs"]).map(Some),
            "set_board" => {
                if let Some(paused) = params["paused"].as_bool() { self.board.paused = paused; }
                if let Some(selectors) = params["selectors"].as_bool() { self.board.selectors = selectors; }
                Ok(Some(json!({"paused": self.board.paused, "selectors": self.board.selectors})))
            }
            "save_layout" => { let path = self.workspace.resolve(text(params, "path")?); self.save_layout(&path, request, host); Ok(None) }
            "load_layout" => {
                let path = self.workspace.resolve(text(params, "path")?);
                self.read_layout_file(&path, request, Some(params["stop_running"].as_bool().unwrap_or(false)));
                Ok(None)
            }
            "export_diagnostics" => { self.export_diagnostics(params["data"].as_bool().unwrap_or(true), request, host); Ok(None) }
            "set_diagnostics" => {
                let mib = params["budget_mib"].as_u64().ok_or("budget_mib is required: the memory recent data is kept within, in MiB (0 keeps none)")?;
                host.keep_recent_data(mib);
                self.console_report = (if mib == 0 { "diagnostics keep no data".to_owned() } else { format!("diagnostics keep the most recent {mib} MiB of data") }, "task");
                Ok(Some(json!({"budget_mib": mib})))
            }
            "clear_board" => self.clear_board(params["stop_running"].as_bool().unwrap_or(false), host).map(Some),
            "run_recipe" => {
                let parameters = params["parameters"].as_object().cloned().unwrap_or_default();
                self.read_recipes(Some(text(params, "name")?), Some(parameters), Some((params["start"].as_bool().unwrap_or(true), origin_text)), request);
                Ok(None)
            }
            _ => Err(format!("{name} is not a workbench command")),
        }
    }

    /// One plugin fact, applied on the owner turn.
    pub fn on_event(&mut self, event: Event, host: &mut dyn Host) {
        // An answer that came is what the state then shows; one that failed is said here.
        if !matches!(&event, Event::Answered { result: Ok(_), .. }) { zlc_core::journal::note_with("workbench", "event", || event.journal()); }
        match event {
            Event::Opened { instance, working_point } => self.instance_opened(&instance, working_point, host),
            Event::Failed { instance, error } => self.instance_failed(&instance, error, host),
            Event::Displaced { instance, error } => self.instance_displaced(&instance, error, host),
            Event::Closed { instance, error } => self.instance_closed(&instance, error, host),
            Event::Disconnected { instance, call, error } => self.instance_disconnected(&instance, &call, &error),
            Event::Reconnected { instance, changed } => self.instance_reconnected(&instance, &changed, host),
            Event::Facts { instance, facts } => self.device_facts(&instance, facts, host),
            Event::Answered { ticket, result } => self.answered(ticket, result, host),
            Event::Unanswered { ticket, error } => self.unanswered(ticket, error, host),
            Event::Lifecycle { current, revision, event } => {
                if current.load(std::sync::atomic::Ordering::Acquire) == revision { self.on_event(*event, host); }
                return;
            }
            Event::SerialFaults { instance, faults, event } => {
                // A resolve's answer is its search's; any other, an open's.
                let searched = matches!(*event, Event::Answered { .. });
                self.serial_faults_met(&instance, faults, searched);
                self.on_event(*event, host);
                return;
            }
            Event::Log { instance, line } => self.log_line(&instance, line),
            Event::RunStarted { run } => self.run_started(&run),
            Event::Followed { instance, order, hosted } => self.run_followed(&instance, order, &hosted),
            Event::RunDirectory { run, directory } => self.run_directory(&run, directory),
            Event::RunReady { run } => self.run_ready(&run),
            Event::RunProgress { run, message, current, total } => {
                if let Some(record) = self.run_mut(&run) { record.progress = Some(json!({"message": message, "current": current, "total": total})); }
            }
            Event::RunRequest { run, request } => self.run_requested(&run, request),
            Event::RunArtifact { run, artifact } => { if let Some(record) = self.run_mut(&run) { record.artifacts.push(artifact); } }
            Event::RunAcquire { run, ticket, node, completion } => self.run_acquire(&run, ticket, &node, &completion, host),
            Event::RunSnapshot { run, ticket, wait } => self.run_snapshot(&run, ticket, wait),
            Event::RunFinished { run, outcome, error, generation } => self.run_finished(&run, &outcome, error, generation, host),
        }
        self.proceed(host);
    }

    /// One line into a device's log (its Log window, `logs/devices/<instance>.log`), the oldest
    /// going once it holds `LOG_LINES`.
    pub(crate) fn log_line(&mut self, instance: &str, line: String) {
        let log = self.logs.entry(instance.to_owned()).or_default();
        if log.len() >= LOG_LINES { log.pop_front(); }
        log.push_back(line);
    }

    /// What the workbench itself says into a device's log -- its open failing, its being looked for
    /// again -- stamped as the device's own lines are (`[HH:MM:SS] ...`), so the Log window and the
    /// diagnostics archive have it beside them, for every device type.
    pub(crate) fn log_device(&mut self, instance: &str, what: &str) {
        self.log_line(instance, format!("[{}] {what}", workspace::local_clock()));
    }

    /// A device's Log window: its newest `lines` lines, after v2's words when its code tells its log nothing.
    pub(crate) fn device_log(&self, device: &str, lines: usize) -> Vec<String> {
        let mut log = self.logs.get(device).map(|log| log.iter().skip(log.len().saturating_sub(lines)).cloned().collect::<Vec<_>>()).unwrap_or_default();
        if self.devices.get(device).is_some_and(|live| live.working_point["narrates"] == false) {
            log.insert(0, "(this device type does not narrate its own interactions yet; fabric lines naming it appear once published)".into());
        }
        log
    }

    /// An answer: what it was for takes it. An answer of a node's plugin to a query moves its queue:
    /// what waits to be asked of the node goes.
    fn answered(&mut self, ticket: u64, result: Result<Value, String>, host: &mut dyn Host) {
        let lane = self.tickets.get(&ticket).and_then(Ticket::node).map(str::to_owned);
        self.take_answer(ticket, result, host);
        if let Some(node) = lane { self.resume_asks(&node); }
    }

    fn take_answer(&mut self, ticket: u64, result: Result<Value, String>, host: &mut dyn Host) {
        let Some(purpose) = self.tickets.remove(&ticket) else { return };
        match purpose {
            Ticket::Prepare { node, frozen, origin, acquisition } => self.prepared(&node, ticket, frozen, origin, acquisition, result, host),
            Ticket::Discard => {},
            Ticket::Query { node, name } => self.query_answered(&node, ticket, &name, result, host),
            Ticket::Estimate { request, .. } => self.replies.push((request, result.or_else(|error| Ok(json!({"status": "unknown", "reason": error}))))),
            Ticket::Fields { device, request } => {
                let latest = self.devices.get(&device).and_then(|live| live.fields_ticket);
                if latest != Some(ticket) {
                    // Whom the reading that took its place answers, while that is under way: nobody, where it is the
                    // program's own (after a tune, or Stop all). The rows that one brings are then this one's answer.
                    let next = match latest.and_then(|latest| self.tickets.get_mut(&latest)) { Some(Ticket::Fields { request, .. }) => Some(request), _ => None };
                    let error = match (result, next) {
                        (Ok(_), Some(nobody @ None)) => { *nobody = request; return; }
                        (Err(error), Some(None)) => error,
                        _ => "This device reading was superseded; read the current device again.".into(),
                    };
                    if let Some(request) = request { self.replies.push((request, Err(error))); }
                    return;
                }
                if let (Some(live), Ok(fields)) = (self.devices.get_mut(&device), &result) { live.fields = Some(fields.clone()); }
                // The reply is what the state's rows say (TunableField), not the plugin's raw read.
                let rows = self.devices.get(&device).and_then(|live| live.fields.as_ref().map(|read| zlc_core::rows::facts(&self.tunable_rows(&device, live, read))));
                if let Some(request) = request { self.replies.push((request, result.map(|_| json!({"device": device, "fields": rows})))); }
            }
            Ticket::Command { request } => self.replies.push((request, result)),
            Ticket::Discover { type_id } => self.discovered(&type_id, result),
            Ticket::Resolve { device } => self.resolved(ticket, &device, result),
            Ticket::Publish { device, published, request } => self.published(&device, published, request, result),
            Ticket::Selection { node, panel, selection } => self.selection_patched(&node, ticket, &panel, &selection, result),
            Ticket::Snapshot { run, device } => self.bench_answered(&run, &device, ticket, result),
            Ticket::ApparatusRead { path, request: Some(request) } => { let loaded = self.apparatus_read(&path, result); self.replies.push((request, loaded)); }
            Ticket::ApparatusRead { path, request: None } => self.apparatus_reread(&path, result),
            Ticket::ApparatusSaved { path, tree, request } => { let saved = self.apparatus_saved(&path, tree, result); self.replies.push((request, saved)); }
            Ticket::LayoutRead { path, request, load } => { let read = self.layout_read(&path, load, result, host); self.replies.push((request, read)); }
            Ticket::LayoutSaved { document, request } => { let saved = self.layout_saved(document, result, host); self.replies.push((request, saved)); }
            Ticket::Diagnostics { request } => { let exported = self.diagnostics_exported(result); self.replies.push((request, exported)); }
            Ticket::RunRecord { run, record } => self.run_recorded(&run, record, result),
            Ticket::Recipes { request, run } => { let read = self.recipes_read(run, result, host); self.replies.push((request, read)); }
            Ticket::DraftFiles { node, key, start } => self.draft_files_read(&node, ticket, key, start, result, host),
            Ticket::Restart { device, port, request } => self.port_restarted(&device, &port, request, result, host),
            Ticket::Reconnect { device, request } => self.reconnect_answered(&device, request, result),
            Ticket::FieldsToTune { device, tune, request } => self.fields_to_tune(&device, &tune, request, result),
            Ticket::Tune { device, field, unit, request } => {
                if let Ok(readback) = &result { self.show_readback(&device, &field, unit.as_deref(), readback); }
                let reply = result.map(|readback| json!({"device": device, "readback": readback}));
                let tuned = reply.is_ok();
                self.replies.push((request, reply));
                // What it moved beside that field; the rest is as it was.
                if tuned { let _ = self.read_device(&device, None, false, Reread::No, None); }
            }
        }
    }

    /// A query its plugin's code did not answer: a draft query or a region's waits to be asked
    /// again; any other asker is answered with the failure.
    fn unanswered(&mut self, ticket: u64, error: String, host: &mut dyn Host) {
        match self.tickets.get(&ticket) {
            Some(Ticket::Query { node, .. } | Ticket::Selection { node, .. }) => {
                let node = node.clone();
                self.tickets.remove(&ticket);
                self.query_unanswered(&node, ticket);
            }
            _ => self.take_answer(ticket, Err(error), host),
        }
    }

    /// The Runtime's signals changed: source bundles, previews and a start that waits for one act on it. Whether that opened a panel.
    pub fn on_runtime(&mut self, host: &mut dyn Host) -> bool {
        let before = self.board.panels.len();
        self.refresh_bundles(host);
        self.open_previews(host);
        self.launch_pending(host);
        self.tell_outcomes(std::time::Instant::now(), host);
        self.sync_console_report(host);
        before != self.board.panels.len()
    }

    /// What a device is called (v2 session.device_labels): its role, else its instance id.
    pub fn device_label(&self, instance: &str) -> String {
        self.devices.get(instance).map(|live| live.entry.role.clone()).filter(|role| !role.is_empty()).unwrap_or_else(|| instance.to_owned())
    }

    /// The units an open device's apparatus entry keeps (field -> spelling): none for a field never picked.
    pub fn device_units(&self, instance: &str) -> BTreeMap<String, String> {
        self.devices.get(instance).map(|live| live.entry.units.clone()).unwrap_or_default()
    }

    /// The command `stop_all`: every run is stopped; the desktop drives the outputs safe, and it is answered once it has (`made_safe`).
    pub fn stop_everything(&mut self, origin: &Origin, request: u64, host: &mut dyn Host) {
        if !origin.is_operator() { self.owe("stop_all", &Value::Null, request); }
        self.stop_all(host);
    }

    pub(crate) fn stop_all(&mut self, host: &mut dyn Host) {
        let nodes: Vec<String> = self.nodes.iter().map(|node| node.id.clone()).collect();
        for node in nodes { let _ = self.stop_node(&node, host); }
    }

    /// The sections every state message carries (WORKBENCH_COMMANDS.md §3).
    pub fn state(&self, host: &dyn Host) -> Map<String, Value> {
        let signals = host.signals();
        let mut sections = Map::new();
        sections.insert("workspace".into(), json!({
            "root": self.workspace.root, "data": self.workspace.data(), "today": self.workspace.today(), "pulses": self.workspace.pulses(), "layouts": self.workspace.layouts(),
            "layout": {"path": self.board.path, "dirty": self.board.dirty}, "notes": self.notes}));
        sections.insert("apparatus".into(), self.apparatus_state());
        sections.insert("device_types".into(), Value::Array(self.device_types()));
        sections.insert("node_types".into(), Value::Array(self.node_types()));
        sections.insert("devices".into(), Value::Array(self.device_rows()));
        sections.insert("logic".into(), Value::Array(self.nodes.iter().map(|node| self.node_row(node, &signals, host)).collect()));
        sections.insert("board".into(), self.board_state(&host.panels(), &signals));
        sections
    }

    /// The logic nodes' rows alone (what a Figure Viewer's page draws of them).
    pub fn logic_rows(&self, host: &dyn Host) -> Value {
        let signals = host.signals();
        Value::Array(self.nodes.iter().map(|node| self.node_row(node, &signals, host)).collect())
    }

    /// The node types that can run on saved data, for a Figure Viewer's chooser.
    pub fn pure_processors(&self) -> Value {
        Value::Array(self.catalog.nodes().filter(|item| item.pure_processor() && item.addable.unwrap_or(true))
            .map(|item| json!({"type_id": item.type_id, "label": item.label(), "description": item.description})).collect())
    }

    /// Whether a node of this id stands on this board.
    pub fn has_node(&self, id: &str) -> bool { self.node(id).is_some() }

    /// Everything goes at once: each node's run is told to stop, its plugin instance closes, its signals are withdrawn.
    pub fn close_nodes(&mut self, host: &mut dyn Host) {
        self.stop_all(host);
        for node in std::mem::take(&mut self.nodes) { self.plugins.close(&zlc_core::control::node_instance(&node.id)); }
        self.tickets.clear();
    }

    /// Put the sections into a state message, ordering `panels` as the board does.
    pub fn decorate(&self, state: &mut Value, host: &dyn Host) {
        if let Some(object) = state.as_object_mut() { object.extend(self.state(host)); }
        if let Some(rows) = state["panels"].as_array_mut() {
            let order = |row: &Value| row["id"].as_str().and_then(|id| self.board.position(id)).unwrap_or(usize::MAX);
            rows.sort_by_key(order);
            for row in rows.iter_mut() {
                if let Some(entry) = row["id"].as_str().and_then(|id| self.board.get(id)) {
                    if let Some(title) = &entry.title { row["title"] = json!(title); }
                }
            }
        }
    }

    /// Why a panel's science may not change now (a running Task shows it), if it may not.
    pub fn panel_frozen(&self, panel: &str, signal: &str) -> Option<String> {
        let task = self.active_task()?;
        self.task_protected_signals(task).contains(signal).then(|| {
            let _ = panel;
            format!("{} is running: this panel's source and fates are fixed until it stops", task.name)
        })
    }

    /// v2 Pause: the board's pictures hold still (derivations go on); Resume shows the newest.
    pub fn paused(&self) -> bool { self.board.paused }

    /// Which ROI/fit outputs each panel publishes: panel -> {output: false} (absent = published).
    pub fn published_outputs(&self) -> Map<String, Value> {
        self.board.panels.iter().filter(|entry| !entry.published_outputs.is_empty())
            .map(|entry| (entry.panel.clone(), Value::Object(entry.published_outputs.clone()))).collect()
    }

    /// Each board panel's update interval (ms).
    pub fn panel_intervals(&self) -> BTreeMap<String, u64> {
        self.board.panels.iter().map(|entry| (entry.panel.clone(), entry.interval_ms)).collect()
    }

    /// Each panel's Overlay: the judgement signal its image is drawn with.
    pub fn panel_overlays(&self) -> BTreeMap<String, String> {
        self.board.panels.iter().filter(|entry| !entry.overlay_signal.is_empty())
            .map(|entry| (entry.panel.clone(), entry.overlay_signal.clone())).collect()
    }

    /// The application added or closed a panel by its own command.
    pub fn panel_added(&mut self, panel: &str) { self.board.add(panel); }
    /// A closed panel's region gives back what it set (v2 `_remove_panel_now`).
    pub fn panel_closed(&mut self, panel: &str) {
        if self.panel_said.as_ref().is_some_and(|(said, _)| said == panel) { self.panel_line_over(); }
        self.board.remove(panel);
        self.routed_selections.remove(panel);
        self.restore_producer_draft(panel);
    }

    /// Each active run as its node's plugin instance knows it: (that instance, the run, the device
    /// instances it claims). The pulse desk holds a run's board commands to them.
    pub fn active_runs(&self) -> Vec<(String, String, Vec<String>)> {
        self.nodes.iter().filter_map(|node| self.active_run(node).map(|run| (zlc_core::control::node_instance(&node.id), run.id.clone(),
            run.claims.iter().map(|claim| claim.device.clone()).collect()))).collect()
    }

    /// The active run that holds a device instance, if one does (the pulse
    /// editor may not drive a sequencer a run holds).
    pub fn device_claimant(&self, device: &str) -> Option<String> { self.claims_on(device).into_iter().next().map(|claim| claim.node_name) }

    /// The record an outside driver keeps of the devices it holds (see [`DeviceUsers`]).
    pub fn device_users(&self) -> DeviceUsers { self.device_users.clone() }

    /// A node's run, when it has reached `until` (`ready`, `terminal`, `request`).
    pub fn wait_reached(&self, node: &str, until: &str) -> Option<Value> {
        let node = self.node(node)?;
        let run = node.run.as_deref().and_then(|run| self.run(run))?;
        let reached = match until {
            "ready" => run.ready || run.terminal(),
            "request" => run.request.is_some() || run.terminal(),
            _ => run.terminal(),
        };
        reached.then(|| run.row())
    }
}

#[cfg(test)]
pub(crate) mod testing;
