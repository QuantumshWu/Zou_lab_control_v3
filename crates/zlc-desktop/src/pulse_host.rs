//! The pulse board and the Pulse Editor (docs/PULSE_V3.md). The board's own commands -- a plugin
//! run's play, report wait, Stop, estimate, a document's description and a lane's schedule -- are
//! answered where they arrive by the [`PulseDesk`], off the window's turn: a run's commands are held
//! to the claims the window last stated, and the window hears only a coalesced notice that what it
//! shows of the board may have changed. The editor lives on the window's turn ([`PulseHost`]); its
//! jobs run on lanes off it (the board's, one at a time in order; SAFE beside it; the operator's scan
//! program in the science interpreter; the preview's drawing; the files' reading and writing), and
//! its view is made only when something it shows changed. The board's SAFE is one of Stop all's safe
//! actions, and the sequencer apparatus devices (`sequencer.virtual|hardware|local`) are native:
//! opening one attaches the board the editor and the runs share.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, mpsc};
use std::time::Duration;

use serde_json::{Map, Value, json};
use zlc_bus::catalog::PulseWait;
use zlc_core::control::SafeActions;
use zlc_plot::configuration::PlotLabels;
use zlc_plot::configuration::resolve::Defaults;
use zlc_plot::fit::FitEngine;
use zlc_plot::interaction::gesture::InteractionDefaults;
use zlc_plot::render::panel::NativeRendererFactory;
use zlc_plot::session::{EngineFitLayer, PlotSession, SessionServices};
use zlc_pulse::board::{Board, Leave, World};
use zlc_pulse::run::{ScanAxes, ScanRows, apply_run_plan, describe_document, done_json, estimate_document, fire_loaded, load_sequence, read_document, run_sequence};
use zlc_pulse::json::Json;
use zlc_pulse::model::Sequence;
use zlc_pulse::scan::ScanTable;
use zlc_pulse::scan_plan::{ScanPlanRequest, effective_inner, prepare_application};
use zlc_pulse::transport::Event;
use zlc_pulse_editor::editor::{Deployed, Editor, Write};
use zlc_pulse_editor::session::{Going, Job, Outcome};
use zlc_pulse_editor::{tables, to_value};
use zlc_plugin_host::{HostEvent, PluginHost};

use zlc_workbench::diagnostics::{DocumentSource, NamedDocument};

use crate::science::Front;

/// The Pixels panel id the Preview page's timeline is delivered as.
pub const PREVIEW_PANEL: &str = "pulse-preview";
/// Stop all's name for the board's SAFE.
pub const SAFE_OUTPUT: &str = "pulse-streamer";
/// The contract family of a pulse document chosen as a node's workspace resource.
pub const PULSE_CONTRACT: &str = "zlc.pulse/";

/// The files a pulse document names: its Subpulse files, found as its reader finds them (beside it).
pub fn named_by_pulse(path: &Path) -> Vec<PathBuf> {
    zlc_pulse::codec::read_pulse_document(path).map(|(sequence, _)| sequence.components.iter().filter(|component| component.from_file())
        .map(|component| PathBuf::from(&component.config_path)).collect()).unwrap_or_default()
}

/// What a lane, the desk or a worker tells the window's turn.
pub enum PulseEvent {
    Outcome(Outcome),
    /// The answer to a board command the window or a client of the bus gave.
    Reply { request: u64, result: Result<Value, String> },
    /// What the window shows of the board may have changed (coalesced: one notice until it is taken).
    Touched,
    /// The file of an editor command was read ahead, or written.
    Filed(Box<Filed>),
    /// A Subpulse file the open pulse resolves changed on the disk.
    FilesChanged,
    /// A native sequencer device opened (or did not); `took`: its own open (its world's and its board's);
    /// `faults`: each serial port that would not open on its way (its server's).
    Opened { instance: String, result: Result<(Arc<Board>, Option<Served>), String>, took: Duration, faults: Vec<zlc_workbench::SerialFault> },
    Closed { instance: String, error: Option<String> },
    /// A preview front, the words above it and its axes (what the page hit-tests).
    Preview { result: Result<(Front, String, Vec<Value>), String>, key: String },
    /// A pointer message the preview handled: its new front and axes when the picture changed.
    Gesture(Result<Option<(Front, Vec<Value>)>, String>),
    /// The preview was saved, or not, and the request still to be answered with that.
    PreviewSaved { request: Option<u64>, result: Result<PathBuf, String> },
    /// A line of a native sequencer's device log (the local pulse server's narration).
    Log { instance: String, line: String },
    /// The local pulse server says who owns its board now (its `pulse-owner` line): a client's
    /// address, or None while nobody does.
    Owner { instance: String, owner: Option<String> },
    /// Closing the window: the board is SAFE and every connection let go, or the last file is written (`PulseHost::shutdown`).
    ShutDown,
}

/// An editor command as it was given; `leave`: the board's to play, of then.
pub struct Turn { action: String, args: Map<String, Value>, operator: bool, request: u64, leave: Option<Leave> }

/// What the files' lane has done for an editor command.
pub enum Filed {
    /// The file it reads was read ahead: it is carried out now.
    Read(Turn, PathBuf),
    /// The file it writes is on the disk, or why it is not: it has come about now, or has not.
    Written { request: u64, write: Write, result: Result<(), String> },
}

/// [`PulseHost::open_recorded`]'s name among the editor's commands.
const OPEN_RECORDED: &str = "open_recorded_pulse";

pub type Post = Arc<dyn Fn(PulseEvent) + Send + Sync>;

fn lock<T>(held: &Mutex<T>) -> MutexGuard<'_, T> { held.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) }

/// One worker thread taking work in order.
pub(crate) struct Lane(mpsc::Sender<Box<dyn FnOnce() + Send>>);

impl Lane {
    pub(crate) fn new(name: &str) -> Lane {
        let (sender, receiver) = mpsc::channel::<Box<dyn FnOnce() + Send>>();
        let _ = std::thread::Builder::new().name(format!("zlc-{name}")).spawn(move || { for work in receiver { work(); } });
        Lane(sender)
    }
    pub(crate) fn run(&self, work: impl FnOnce() + Send + 'static) { let _ = self.0.send(Box::new(work)); }
}

/// The world a virtual board plays into: line D's `simulation.board`.
struct PluginWorld { host: PluginHost, instance: String }

impl World for PluginWorld {
    fn play_run(&self, timeline: &Json, begins: u64, _stop: &Arc<Event>) -> zlc_pulse::Result<()> {
        let ticks = timeline.get("duration_ticks").and_then(Json::as_int).unwrap_or(0) as f64;
        let clock = timeline.get("clock_hz").and_then(Json::as_f64).unwrap_or(1.0);
        let deadline = Duration::from_secs_f64(ticks / clock + 30.0);
        self.host.spi(&self.instance, "play_run", json!([to_value(timeline), begins]), json!({}), deadline).map(|_| ())
            .map_err(|error| zlc_pulse::Error::new(zlc_pulse::Kind::Runtime, format!("{}: {error}", self.instance)))
    }
    fn safe(&self) { let _ = self.host.spi(&self.instance, "safe", json!([]), json!({}), Duration::from_secs(5)); }
}


/// One `pulse_run` stage of a run (or a client): `load` (LOAD only, v2
/// `arm_sequencer`), `fire` (FIRE what that LOAD put on the board) or both.
/// `pinned`: the pulse the run began with, its Subpulses resolved -- played as it is, the file
/// not read again (a run plays the pulse it began with, whatever the file holds meanwhile).
/// `leave`: the board's, of when it was asked for.
fn play(board: &Arc<Board>, leave: &Leave, stage: &str, document: &Path, pinned: Option<&Arc<Sequence>>, loaded: Option<&Value>, values: &[(String, (f64, String))],
        scan: Option<&ScanRows>, native: Option<&ScanPlanRequest>, runs: u64, sweeps: u64) -> (Result<Value, String>, Option<(PathBuf, Arc<Sequence>)>, Option<Arc<Value>>) {
    if stage == "fire" {
        let Some(loaded) = loaded else { return (Err("stage fire plays what this run's stage load put on the board; load it first".into()), None, None) };
        let expected = &loaded["applied"]["program"];
        let digest = expected["digest"].as_str().expect("native LOAD receipt has a digest");
        let held = match board.applied() { Ok(Some(held)) => held, Ok(None) => return (Err("the board no longer holds the loaded pulse".into()), None, None),
            Err(error) => return (Err(error.message), None, None) };
        if held.program.digest() != digest || json!(&*held.rows) != expected["rows"] {
            return (Err("the board no longer holds the program and scan table this run loaded; load it again".into()), None, None);
        }
        return match fire_loaded(board, leave, digest, runs, sweeps) {
            Ok(receipt) => {
                let mut receipt = to_value(&receipt);
                // Named columns and API inputs belong to the accepted LOAD; FIRE
                // supplies its own execution identity, applied state and timing.
                for field in ["scan", "api_values"] { if let Some(value) = loaded.get(field) { receipt[field] = value.clone(); } }
                (Ok(receipt), None, None)
            }
            Err(error) => (Err(error.message), None, None),
        };
    }
    let (path, sequence) = match pinned {
        Some(pinned) => (zlc_pulse::codec::absolute(document), pinned.clone()),
        None => match read_document(document) { Ok((path, sequence)) => (path, Arc::new(sequence)), Err(error) => return (Err(error.message), None, None) },
    };
    let played = if let Some(native)=native {
        prepare_application(&sequence,native,values,&board.description().geometry)
            .and_then(|plan|apply_run_plan(board,leave,&plan,(stage!="load").then_some((runs,sweeps))))
    } else if stage == "load" { load_sequence(board, leave, &sequence, values, scan) } else { run_sequence(board, leave, &sequence, values, scan, runs, sweeps) };
    match played {
        Err(error) => (Err(error.message), None, None),
        Ok(receipt) => {
            let loaded = (stage == "load").then(|| Arc::new(to_value(&receipt)));
            (Ok(to_value(&receipt)), Some((path, sequence)), loaded)
        }
    }
}

/// Full applied facts and quantized rows remain native. The plugin gets only
/// the receipt identity, Config witness and table dimensions it needs to proceed.
fn accept_native_receipt(plugins: &PluginHost, run: &str, handle: &str, request: &ScanPlanRequest,
                         board: &Board, receipt: &mut Value) -> Result<(), String> {
    let held = board.applied().map_err(|e|e.message)?.ok_or("the board has no applied native scan")?;
    let sequence = held.source.as_ref().ok_or("the board has no applied pulse source")?;
    let played = receipt["scan"].is_object().then(|| ScanRows { fields: strings(&receipt["scan"]["fields"]), rows: rows(&receipt["scan"]["rows"]) });
    let effective = effective_inner(sequence, &request.plan, played.as_ref()).map_err(|e|e.message)?;
    crate::plugin_services::accept_scan_pulse(plugins, run, handle, effective, receipt["applied"].clone()).map_err(|e|e.to_string())?;
    let mut compact = json!({"applied":{"config":receipt["applied"]["config"],
        "program":{"digest":receipt["applied"]["program"]["digest"]}},
        "scan":{"handle":handle,"outer_index":request.outer_index,"fields":played.as_ref().map(|p|p.fields.clone()).unwrap_or_default(),
                "row_count":request.plan.inner_count()}});
    for key in ["command_id","api_values"] { if let Some(value) = receipt.get(key) { compact[key] = value.clone(); } }
    *receipt = compact;
    Ok(())
}

/// The apparatus device the board is: its instance, a local server child, and for the virtual
/// board the plugin instance of its world side (line D's simulation.board, simulation group).
/// `published`: Remote on -- the board's own pulse server admits other computers,
/// one of which now drives it; this application leaves it alone (Stop excepted).
/// `holder`: who holds the board, as its local pulse server last said.
struct Given { instance: String, child: Option<Served>, world: Option<String>, published: bool, holder: Holder }

/// Who holds the board of the pulse server this application started, as the server says
/// (`pulse-owner`): this application's own client (also until the server says otherwise), another
/// client of the server (`Elsewhere`: a bench peer while Remote is on, or another program on this
/// computer), or nobody since that other client let it go (`Released`). Held elsewhere or let go,
/// this application's client sends the board nothing ([`Board::hold_elsewhere`]): a request would
/// take the board over, and nothing here takes it over unasked. Remote off takes it back
/// ([`PulseHost::admit_peers`]), as does opening the device again; a peer that leaves while Remote is
/// on leaves the board SAFE and held by nobody, published as the operator left it.
#[derive(Clone, Debug, PartialEq)]
enum Holder { Here, Elsewhere(String), Released(String) }

impl Holder {
    /// Why this application's client sends the board nothing, and what takes it back (None: it is this application's).
    fn refusal(&self, published: bool) -> Option<String> {
        let back = if published { "withdraw Remote to take it back here" } else { "open the device again to take it back here" };
        match self {
            Holder::Here => None,
            Holder::Elsewhere(who) => Some(format!("the pulse board is held by {who}: its pulse server gave that client the board, so this \
                                                    application sends it nothing -- {back}")),
            Holder::Released(who) => Some(format!("the pulse board is held by nobody: {who} held it and let it go (its pulse server made it SAFE), \
                                                   and this application has not taken it back -- {back}")),
        }
    }

    /// The device's `held_by` fact: who holds the board while it is not this application's.
    fn held_by(&self) -> Option<String> {
        match self { Holder::Here => None, Holder::Elsewhere(who) => Some(who.clone()), Holder::Released(who) => Some(format!("nobody ({who} let it go)")) }
    }

    /// The device log's line for a change to this holder.
    fn line(&self, published: bool) -> String {
        match self {
            Holder::Here => "ZLC HELD HERE: this application's client holds the board again".into(),
            Holder::Elsewhere(who) => format!("ZLC HELD BY {who}: this application's commands to the board are refused until it is this application's again"),
            Holder::Released(who) => format!("ZLC HELD BY NOBODY: {who} let the board go (its pulse server made it SAFE); this application does not take \
                                              it back by itself -- {}", if published { "withdraw Remote to take it back" } else { "open the device again to take it back" }),
        }
    }
}

/// Who `owner` (`ip:port`, as the pulse server names a client) is to the operator: a bench peer by
/// its address, or another program on this computer.
fn holder_name(owner: &str) -> String {
    match owner.parse::<std::net::SocketAddr>() {
        Ok(address) if address.ip().to_canonical().is_loopback() => format!("another program on this computer ({owner})"),
        Ok(address) => format!("{} (bench peer)", address.ip().to_canonical()),
        Err(_) => owner.to_owned(),
    }
}

/// The pulse server this application started for `sequencer.local`: its
/// process, its port, and the line it hears admission on (`admit` / `refuse`;
/// the line closing ends the server, which drives the board SAFE first); the
/// transport its row asked for (`backend`) and what its ready line says it took.
/// Its job ends it and what it started (Vivado) with this application, crash or not.
pub struct Served { child: std::process::Child, port: u16, control: Option<std::process::ChildStdin>, backend: String, ready: Value, _job: zlc_core::process::Job }

/// The transport a local board's server took, as its `device_info` says it: `UART COM5`,
/// `JTAG-to-AXI (Vivado)`, `memory mock`; `ready` is the server's ready line.
fn transport_taken(ready: &Value) -> String {
    match ready["transport"].as_str() {
        Some("uart") => format!("UART {}", ready["uart_port"].as_str().unwrap_or("?")),
        Some("jtag-axi") => "JTAG-to-AXI (Vivado)".into(),
        Some("memory") => "memory mock".into(),
        other => other.unwrap_or("unknown").to_owned(),
    }
}

/// Each port the server's probe tried, with what it came to.
fn probe_attempts(ready: &Value) -> Vec<&str> { ready["attempts"].as_array().into_iter().flatten().filter_map(Value::as_str).collect() }

/// What the Init or Apply line says of the open: a row on Auto (`backend`) that came up over JTAG
/// (a resident Vivado of 1-2 GB, a 20 s open) rather than its UART, with what the server's probe
/// tried -- the one note whether Init found no UART first or the row named a port no board answered on.
fn transport_note(backend: &str, ready: &Value) -> Option<String> {
    if backend != "auto" || ready["transport"] != "jtag-axi" { return None; }
    let attempts = probe_attempts(ready);
    let tried = if attempts.is_empty() { String::new() } else { format!(": no board UART answered ({})", attempts.join("; ")) };
    Some(format!("opened over JTAG-to-AXI under Auto, not its UART{tried}"))
}

impl Served {
    fn end(mut self) {
        drop(self.control.take());
        let until = std::time::Instant::now() + Duration::from_secs(5);
        while std::time::Instant::now() < until {
            if let Ok(Some(_)) = self.child.try_wait() { return; }
            std::thread::sleep(Duration::from_millis(50));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The virtual sequencer's world side: one plugin instance it opens and closes with itself, so
/// the apparatus has one virtual sequencer row as in v2 (whose sequencer.virtual drove the world).
fn world_instance(instance: &str) -> String { format!("{instance}_world") }


// ---------------------------------------------------------------- the desk
/// A plugin run's use of the board: its name, each pulse document as its first play read it (every
/// later stage plays that pulse, never the file again: a run plays the pulse it began with), each
/// of those whose file it has said changed meanwhile (said once), the FIRE it sent last (its number,
/// `zlc_pulse::board::Fired`: the board may not have answered it), the program its `load` stage put
/// on the board, its `pulse_run`s still on the lane, and whether it has ended.
#[derive(Default)]
struct RunUse { name: String, pinned: BTreeMap<PathBuf, Arc<Sequence>>, told: BTreeSet<PathBuf>, fire: Option<u64>, loaded: Option<Arc<Value>>,
                in_flight: usize, ended: bool }

/// What the window last stated of the workbench's runs, by their node's plugin instance: each
/// active run's name and the devices it claims (a run's board commands are held to them).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Claims(pub BTreeMap<String, (String, Vec<String>)>);

/// The apparatus device the board is, as the desk needs it: its instance, its world's plugin
/// instance (the virtual board's), and whether another computer drives it now (Remote on).
#[derive(Clone)]
struct Device { instance: String, world: Option<String>, published: bool }

/// Who asked a board command.
pub enum Who {
    /// A plugin run: the plugin host's id of it and its node's plugin instance.
    Run { hosted: String, instance: String },
    /// The window or a client of the bus; `claimant`: the run that holds the board, if one does.
    Client { claimant: Option<String> },
}

/// Where an answer goes: the asking run's request, or the window's turn.
pub type Reply = Box<dyn FnOnce(Result<Value, String>) + Send>;

/// One board command, as asked; with the leave to play that the board attached then gave.
struct Asked { who: Who, action: String, command: Value, reply: Reply, leave: Option<Leave> }

/// What a watch thread hears: the board changed, or its run (or its board) is gone.
enum Heard { Changed, Ended }

/// One run's watch of one lane's schedule: the plugin host's id of the run, the watch's name.
#[derive(Clone)]
struct Watch { lane: String, run: String, id: String }

/// A board command that drives the board: refused while another computer drives it.
fn drives(action: &str) -> bool {
    matches!(action, "pulse_fire" | "pulse_hold" | "pulse_step" | "pulse_run" | "pulse_sync" | "pulse_estimate")
}

const PUBLISHED_BOARD: &str = "the pulse board is published on the bench fabric: another computer drives it -- withdraw Remote to use it here";

/// Why a published board's drive command is refused here: who holds it, when another client
/// does, else that it is published.
fn published_refusal(board: Option<&Board>) -> String { board.and_then(Board::held_elsewhere).unwrap_or_else(|| PUBLISHED_BOARD.into()) }

/// The board commands a plugin run gives that the desk answers.
const RUN_COMMANDS: [&str; 6] = ["pulse_run", "pulse_wait_done", "pulse_stop", "pulse_estimate", "pulse_describe", "pulse_schedule"];
/// Those the window's and the bus's clients give it (their Stop is the editor's).
const CLIENT_COMMANDS: [&str; 5] = ["pulse_run", "pulse_wait_done", "pulse_estimate", "pulse_describe", "pulse_schedule"];

#[derive(Default)]
struct Held {
    board: Option<Arc<Board>>,
    device: Option<Device>,
    /// None until the window first states them.
    claims: Option<Claims>,
    /// A run's commands asked before the window stated its claims: judged at the next statement.
    parked: Vec<Asked>,
}

struct Desk {
    /// The board's lane: one piece of work with it at a time, in order (the editor's too).
    device: Lane,
    safe: Lane,
    post: Post,
    /// The workspace a relative document path is in.
    root: Mutex<PathBuf>,
    plugins: Mutex<Option<PluginHost>>,
    held: Mutex<Held>,
    runs: Mutex<BTreeMap<String, RunUse>>,
    /// Each watch of a lane's schedule, and how its thread is told to end.
    watches: Mutex<Vec<(Watch, mpsc::Sender<Heard>)>>,
    /// Watch threads still running.
    watching: AtomicUsize,
    /// A notice for the window is on its way.
    noticed: AtomicBool,
    /// Each pulse document played on the board this session (a run's, a client's, the editor's).
    played: Mutex<BTreeSet<PathBuf>>,
}

/// The board's commands, answered off the window's turn by whoever owns each fact: the board its
/// play and its reports, the desk the runs' use of it, the window's last statement their claims.
#[derive(Clone)]
pub struct PulseDesk(Arc<Desk>);

/// A thread that counts itself among the desk's watch threads while it runs.
struct Watching(Arc<Desk>);
impl Drop for Watching { fn drop(&mut self) { self.0.watching.fetch_sub(1, Ordering::SeqCst); } }

fn refused(message: String) -> zlc_plugin_host::CallError { zlc_plugin_host::CallError::new(zlc_plugin_host::ErrorKind::Refused, message) }

impl PulseDesk {
    pub fn new(post: Post) -> PulseDesk {
        PulseDesk(Arc::new(Desk { device: Lane::new("pulse-command"), safe: Lane::new("pulse-safe"), post, root: Mutex::default(),
            plugins: Mutex::default(), held: Mutex::default(), runs: Mutex::default(), watches: Mutex::default(),
            watching: AtomicUsize::new(0), noticed: AtomicBool::new(false), played: Mutex::default() }))
    }

    pub fn set_plugins(&self, plugins: Option<PluginHost>) { *lock(&self.0.plugins) = plugins; }
    fn plugins(&self) -> Option<PluginHost> { lock(&self.0.plugins).clone() }
    pub(crate) fn device_lane(&self) -> &Lane { &self.0.device }
    pub(crate) fn safe_lane(&self) -> &Lane { &self.0.safe }
    /// How many watch threads are running.
    #[cfg(test)]
    pub fn watching(&self) -> usize { self.0.watching.load(Ordering::SeqCst) }

    /// A plugin host event, before the window hears it: a run's board command is answered here
    /// (None: taken), and a run's end lets its use of the board go.
    pub fn hears(&self, event: HostEvent) -> Option<HostEvent> {
        match event {
            HostEvent::Request { instance, run, ticket, op, params, .. }
                if op == "core" && !run.is_empty() && params["command"].as_str().is_some_and(|name| RUN_COMMANDS.contains(&name)) => {
                let action = params["command"].as_str().unwrap_or("").to_owned();
                let mut command = params.get("params").cloned().filter(Value::is_object).unwrap_or_else(|| json!({}));
                let host = self.plugins();
                // Its SAFE is asked for by a run that leaves; the rest, to go on.
                let leaves = action == "pulse_stop";
                let reply: Reply = Box::new(move |result| match host {
                    Some(host) if leaves => host.respond(ticket, result.map_err(refused)),
                    Some(host) => host.grant(ticket, result),
                    None => {}
                });
                // As every catalogue command is: its parameters checked, a control one written in the journal.
                let spec = zlc_bus::catalog::find(&action).expect("the run commands are catalogue commands");
                if let Err(error) = spec.validate(&crate::remote::parameters(&command)) { reply(Err(format!("Invalid {action}: {error}"))); return None; }
                if !spec.read_only { zlc_core::journal::note_with("app", "action", || json!({"action": action, "run": run, "command": command})); }
                crate::remote::workspace_paths(&action, &mut command, &lock(&self.0.root));
                self.ask(Who::Run { hosted: run, instance }, &action, command, reply);
                None
            }
            HostEvent::RunFinished { ref run, .. } => { self.ended(run); Some(event) }
            event => Some(event),
        }
    }

    /// A board command the window or a client gave: answered off the window's turn, as a
    /// [`PulseEvent::Reply`] (false: not one of the desk's).
    pub fn client(&self, action: &str, command: &Value, request: u64, claimant: Option<String>) -> bool {
        if !CLIENT_COMMANDS.contains(&action) { return false; }
        let post = self.0.post.clone();
        self.ask(Who::Client { claimant }, action, crate::remote::parameters(command), Box::new(move |result| post(PulseEvent::Reply { request, result })));
        true
    }

    /// The window's record of the runs and their claims: the commands held for it are judged now.
    pub fn stated(&self, claims: Claims) {
        let parked = {
            let mut held = lock(&self.0.held);
            if held.claims.as_ref() == Some(&claims) && held.parked.is_empty() { return; }
            held.claims = Some(claims);
            std::mem::take(&mut held.parked)
        };
        for asked in parked { self.judge(asked, true); }
    }

    /// The board the editor shows (the apparatus' or its own): the window has a notice of each change of it, whoever
    /// makes it -- a run, a client, the editor, or a pulse by ending -- and each watch is told it, then its changes.
    pub(crate) fn set_board(&self, board: Option<Arc<Board>>) {
        if let Some(board) = &board {
            let desk = Arc::downgrade(&self.0);
            board.on_change(move |_| desk.upgrade().is_some_and(|desk| { PulseDesk(desk).notice(); true }));
        }
        lock(&self.0.held).board = board;
        let watches = std::mem::take(&mut *lock(&self.0.watches));
        for (watch, ending) in watches {
            let _ = ending.send(Heard::Ended);
            self.tell(watch, true);
        }
    }

    fn set_device(&self, device: Option<Device>) { lock(&self.0.held).device = device; }
    fn set_published(&self, published: bool) { if let Some(device) = lock(&self.0.held).device.as_mut() { device.published = published; } }

    /// The window took the notice: the next change is told again.
    pub fn noticed(&self) { self.0.noticed.store(false, Ordering::SeqCst); }
    fn notice(&self) { if !self.0.noticed.swap(true, Ordering::SeqCst) { (self.0.post)(PulseEvent::Touched); } }

    pub(crate) fn world(&self) -> Option<Arc<dyn World>> {
        let host = self.plugins()?;
        let instance = lock(&self.0.held).device.as_ref()?.world.clone()?;
        Some(Arc::new(PluginWorld { host, instance }))
    }

    pub(crate) fn ask(&self, who: Who, action: &str, command: Value, reply: Reply) {
        let leave = lock(&self.0.held).board.as_ref().map(|board| board.leave());
        self.judge(Asked { who, action: action.to_owned(), command, reply, leave }, false);
    }

    /// One command, held to its asker's rights (`decided`: the window has stated the claims since it
    /// was asked, so a run it does not name holds nothing), then answered.
    fn judge(&self, asked: Asked, decided: bool) {
        let mut held = lock(&self.0.held);
        if drives(&asked.action) && held.device.as_ref().is_some_and(|device| device.published) {
            let refusal = published_refusal(held.board.as_deref());
            drop(held);
            return (asked.reply)(Err(refusal));
        }
        // A run may drive only the sequencer it claims; a client may not while a run holds it (v2 device use).
        let verdict = match &asked.who {
            Who::Run { instance, .. } if matches!(asked.action.as_str(), "pulse_run" | "pulse_stop") => {
                match (held.claims.as_ref().and_then(|claims| claims.0.get(instance)), &held.device) {
                    (None, _) if !decided => None,
                    (None, _) => Some(Err(format!("the run of {instance} does not claim the pulse board; its node must require sequencer.streamer"))),
                    (Some((run, _)), None) => Some(Err(format!("run {run} cannot drive the pulse board: no sequencer device is open in the apparatus"))),
                    (Some((run, devices)), Some(device)) if !devices.contains(&device.instance) =>
                        Some(Err(format!("run {run} does not claim the sequencer {}; its node must require sequencer.streamer", device.instance))),
                    (Some((run, _)), Some(_)) => Some(Ok(Some(run.clone()))),
                }
            }
            Who::Client { claimant: Some(holder) } if asked.action == "pulse_run" => Some(Err(format!("device is in use by {holder}"))),
            _ => Some(Ok(None)),
        };
        let name = match verdict {
            // Asked before the window stated its run: judged at its next statement.
            None => { held.parked.push(asked); return; }
            Some(Err(message)) => { drop(held); return (asked.reply)(Err(message)); }
            Some(Ok(name)) => name,
        };
        let board = held.board.clone();
        drop(held);
        let Asked { who, action, command, reply, leave } = asked;
        match action.as_str() {
            "pulse_describe" => {
                let document = PathBuf::from(command["document"].as_str().unwrap_or(""));
                let _ = std::thread::Builder::new().name("zlc-pulse-describe".into())
                    .spawn(move || reply(describe_document(&document).map(|description| to_value(&description)).map_err(|error| error.message)));
            }
            // A read whoever holds the board: a camera aligning its frames to the lane that triggers it claims no sequencer.
            // A run that watches it (`_watch`) is answered now and then told each change by the board itself.
            "pulse_schedule" => {
                let lane = command["lane"].as_str().unwrap_or("").to_owned();
                // Watched from before the answer is read: no change falls between the two.
                let watch = match (&who, command["_watch"].as_str()) {
                    (Who::Run { hosted, .. }, Some(id)) => Some(Watch { lane: lane.clone(), run: hosted.clone(), id: id.to_owned() }),
                    _ => None,
                };
                if let Some(watch) = &watch { self.tell(watch.clone(), false); }
                let answer = schedule(board.as_deref(), &lane);
                if let (Some(watch), Err(_)) = (&watch, &answer) { self.unwatch(|held| held.run == watch.run && held.id == watch.id); }
                reply(answer);
            }
            _ => {
                let Some((board, leave)) = board.zip(leave) else {
                    let missing = if action == "pulse_estimate" { "no pulse board is attached: an estimate compiles for the board's geometry and Config" } else { "no pulse board is attached" };
                    return reply(Err(missing.into()));
                };
                match action.as_str() {
                    "pulse_run" => self.play(who, name, board, leave, command, reply),
                    // A run's Stop answers with what the board said (v2 nodes' sequencer.safe()), before the run goes on.
                    "pulse_stop" => {
                        let safe = board.stop();
                        self.0.safe.run(move || {
                            reply(safe().map(|readback| json!({"status": readback.status, "command_id": readback.command_id}))
                                .map_err(|error| format!("the board did not go SAFE: {}", error.message)));
                        });
                    }
                    "pulse_wait_done" => self.wait(who, board, command, reply),
                    "pulse_estimate" => {
                        let document = PathBuf::from(command["document"].as_str().unwrap_or(""));
                        let points: Vec<_> = command["api_points"].as_array().map(|points| points.iter().map(api_values).collect()).unwrap_or_default();
                        let axes = command["scan"].is_object().then(|| ScanAxes { fields: strings(&command["scan"]["fields"]), columns: rows(&command["scan"]["columns"]) });
                        let _ = std::thread::Builder::new().name("zlc-pulse-estimate".into()).spawn(move || {
                            reply(estimate_document(&board, &document, &points, axes.as_ref()).map(|estimate| to_value(&estimate)).map_err(|error| error.message));
                        });
                    }
                    other => reply(Err(format!("{other} is not a board command"))),
                }
            }
        }
    }

    /// `pulse_run`: one stage of a run's play (or a client's whole play), on the board's lane, with the `leave` of when it
    /// was asked for; what it leaves the run holding is kept before the run hears its answer.
    fn play(&self, who: Who, name: Option<String>, board: Arc<Board>, leave: Leave, command: Value, reply: Reply) {
        let hosted = match &who { Who::Run { hosted, .. } => Some(hosted.clone()), Who::Client { .. } => None };
        let stage = command["stage"].as_str().unwrap_or("run").to_owned();
        if stage != "run" && hosted.is_none() { return reply(Err("stage load and fire are a run's two-step play".into())); }
        board.set_world(self.world());
        let document = PathBuf::from(command["document"].as_str().unwrap_or(""));
        let values = api_values(&command["api_values"]);
        let scan = command["scan"].is_object().then(|| ScanRows { fields: strings(&command["scan"]["fields"]), rows: rows(&command["scan"]["rows"]) });
        let plugins = self.plugins();
        let native = if command["scan_plan"].is_object() {
            if scan.is_some() { return reply(Err("scan and scan_plan are mutually exclusive".into())); }
            let (Some(hosted), Some(plugins)) = (hosted.as_deref(), plugins.as_ref()) else { return reply(Err("scan_plan belongs to a live plugin run".into())) };
            let Some(handle) = command["scan_plan"]["handle"].as_str().filter(|s| !s.is_empty()) else { return reply(Err("scan_plan needs its native handle".into())) };
            let Some(outer_index) = command["scan_plan"]["outer_index"].as_u64().and_then(|v| usize::try_from(v).ok()) else {
                return reply(Err("scan_plan needs an outer point index".into()));
            };
            match crate::plugin_services::scan_plan(plugins, hosted, handle) {
                Ok(plan) => Some((ScanPlanRequest { plan, outer_index }, handle.to_owned())),
                Err(error) => return reply(Err(error.to_string())),
            }
        } else { None };
        let (runs, sweeps) = (command["run_repeats"].as_u64().unwrap_or(1), command["scan_repeats"].as_u64().unwrap_or(1));
        if let Some((native, _)) = &native {
            let expected_sweeps = if native.plan.outer_axis_count() == 0 { native.plan.spec().scan_repeats } else { 1 };
            if stage != "load" && (runs as u128 != native.plan.spec().run_repeats as u128 || sweeps as u128 != expected_sweeps as u128) {
                return reply(Err("pulse repeats differ from the armed native scan plan".into()));
            }
        }
        let absolute = zlc_pulse::codec::absolute(&document);
        let (pinned, told, loaded) = hosted.as_ref().map_or((None, false, None), |hosted| {
            let mut runs = lock(&self.0.runs);
            let used = runs.entry(hosted.clone()).or_default();
            used.name = name.clone().unwrap_or_default();
            used.in_flight += 1;
            (used.pinned.get(&absolute).cloned(), used.told.contains(&absolute), used.loaded.clone())
        });
        let desk = self.clone();
        self.0.device.run(move || {
            // The host is asked now that the run stands among the desk's: an end told before that was heard by nobody
            // here, and one told from now on finds it.
            if let (Who::Run { hosted, instance }, Some(plugins)) = (&who, &plugins) {
                if !plugins.running(instance, hosted) {
                    desk.ended(hosted);
                    desk.played(hosted, None, None, None);
                    return reply(Err("the run is over".into()));
                }
                if plugins.run_stop(instance, hosted).load(Ordering::Relaxed) {
                    desk.played(hosted, None, None, None);
                    return reply(Err("the run was told to stop, so it plays no more".into()));
                }
            }
            let descriptor = native.as_ref().map(|(request, handle)| json!({"handle": handle, "outer_index": request.outer_index}));
            let mismatch = stage == "fire" && loaded.as_ref().and_then(|value| value.get("native_scan")) != descriptor.as_ref();
            let last = || board.last_fire().map(|last| last.number);
            let before = last();
            let (mut result, pin, mut loaded) = if mismatch {
                (Err("stage fire must use the native scan handle and outer point accepted by stage load".into()), None, None)
            } else {
                play(&board, &leave, &stage, &document, pinned.as_ref(), loaded.as_deref(), &values, scan.as_ref(), native.as_ref().map(|(request, _)| request), runs, sweeps)
            };
            // The FIRE it has sent, whether or not that has come to anything: every FIRE goes by this lane.
            let fired = last().filter(|number| Some(*number) != before);
            // The file is looked at only to say, once, that it no longer holds the pulse the run plays.
            let changed = stage != "fire" && !told
                && pinned.as_ref().is_some_and(|pinned| !matches!(read_document(&document), Ok((_, read)) if read == **pinned));
            if let (true, Some(hosted)) = (changed, &hosted) { desk.kept(hosted, &absolute); }
            if let (Some((native, handle)), Some(hosted)) = (&native, &hosted) {
                if let Some(value) = &mut loaded { Arc::make_mut(value)["native_scan"] = descriptor.clone().unwrap_or_default(); }
                if let (Ok(receipt), Some(plugins)) = (&mut result, &plugins) {
                    if let Err(error) = accept_native_receipt(plugins, hosted, handle, native, &board, receipt) { result = Err(error); }
                }
            }
            if let Some((path, _)) = &pin { lock(&desk.0.played).insert(path.clone()); }
            if let Some(hosted) = &hosted { desk.played(hosted, pin, fired, loaded); }
            // The whole pulse and the board as applied are for a run's record.
            else if let Some(receipt) = result.as_mut().ok().and_then(Value::as_object_mut) { receipt.remove("applied"); }
            reply(result);
        });
    }

    /// The pulse documents a diagnostics archive carries: each played on the board this session, the
    /// pulse the board holds now as it holds it, and the Config values it compiles against (its
    /// file, or the values when it follows none). Asks the board: off the window's turn.
    pub fn diagnostic_documents(&self) -> Vec<NamedDocument> {
        let file = |why: &str, path: PathBuf| NamedDocument { why: why.into(), contract: PULSE_CONTRACT.into(), source: DocumentSource::File(path) };
        let held = |why: &str, name: &str, text: String| NamedDocument { why: why.into(), contract: String::new(),
            source: DocumentSource::Held { name: name.into(), bytes: text.into_bytes() } };
        let mut documents: Vec<NamedDocument> = lock(&self.0.played).iter().map(|path| file("played on the board", path.clone())).collect();
        let Some(board) = lock(&self.0.held).board.clone() else { return documents };
        // Held by another client of its server, the board is not asked (a request would take it over): who holds it is said instead.
        match board.held_elsewhere().map_or_else(|| board.applied().map_err(|error| ("the board did not say what it holds", "board-held-pulse-error.txt", error.message)),
                                                 |holder| Err(("who holds the board: another client of its pulse server", "board-holder.txt", holder))) {
            Ok(Some(applied)) => if let Some(source) = applied.source {
                documents.push(held("held by the board (as loaded, its Subpulses resolved)", "board-held-pulse.json", zlc_pulse::codec::sequence_to_tree(&source).readable()));
            },
            Ok(None) => {}
            Err((why, name, text)) => documents.push(held(why, name, text)),
        }
        let (values, _, path) = board.config().held();
        match path {
            Some(path) => documents.push(NamedDocument { contract: String::new(), ..file("Config values the board compiles against", path) }),
            None if !values.is_empty() => if let Ok(tree) = zlc_pulse::codec::config_values_to_tree(&values) {
                documents.push(held("Config values the board compiles against (held, no file)", "board-config-values.json", tree.readable()));
            },
            None => {}
        }
        documents
    }

    /// The editor's document, played on the board by its own Fire, Hold or Step.
    fn editor_played(&self, path: &str) { if !path.is_empty() { lock(&self.0.played).insert(zlc_pulse::codec::absolute(Path::new(path))); } }

    /// What one of a run's `pulse_run`s left it holding; a run that ended meanwhile is let go once its last is in.
    fn played(&self, hosted: &str, pinned: Option<(PathBuf, Arc<Sequence>)>, fired: Option<u64>, loaded: Option<Arc<Value>>) {
        let settle = {
            let mut runs = lock(&self.0.runs);
            let used = runs.entry(hosted.to_owned()).or_default();
            used.in_flight = used.in_flight.saturating_sub(1);
            if let Some((path, sequence)) = pinned { used.pinned.entry(path).or_insert(sequence); used.loaded = loaded; }
            if fired.is_some() { used.fire = fired; }
            used.ended && used.in_flight == 0
        };
        if settle { self.settle(hosted); }
    }

    /// A run's pulse file changed during the run: the sequencer's log says so once for that run, and
    /// that the run keeps playing the pulse it began with.
    fn kept(&self, hosted: &str, path: &Path) {
        let run = {
            let mut runs = lock(&self.0.runs);
            let Some(used) = runs.get_mut(hosted) else { return };
            if !used.told.insert(path.to_owned()) { return; }
            used.name.clone()
        };
        let file = path.file_name().map_or_else(|| path.display().to_string(), |name| name.to_string_lossy().into_owned());
        let line = format!("ZLC PULSE KEPT for {run}: {file} changed during this run; the run keeps playing the pulse it began with, \
                            and the change applies at the next Start");
        let instance = lock(&self.0.held).device.as_ref().map(|device| device.instance.clone());
        if let Some(instance) = instance { (self.0.post)(PulseEvent::Log { instance, line: stamped(&line) }); }
    }

    /// `pulse_wait_done`: FIRE `command_id`'s report, as the board keeps it for whoever asks. A run that watches
    /// it (`_watch`) is answered at once -- the report if it is in, else not done -- and told once when that FIRE
    /// is over. Whoever waits is answered once it has played, or why it has not: at the latest after `timeout_seconds`.
    fn wait(&self, who: Who, board: Arc<Board>, command: Value, reply: Reply) {
        let PulseWait { command_id: id, timeout_seconds } = match serde_json::from_value(crate::remote::parameters(&command)) { Ok(asked) => asked, Err(error) => return reply(Err(error.to_string())) };
        if let (Who::Run { hosted, .. }, Some(watch)) = (&who, command["_watch"].as_str()) {
            let told = |report: zlc_pulse::Result<Option<zlc_pulse::device::DoneReport>>| report.map(|report| to_value(&done_json(report.as_ref()))).map_err(|error| error.message);
            let now = board.wait_report(id, Some(Duration::ZERO));
            let playing = matches!(now, Ok(None));
            reply(told(now));
            let Some(host) = self.plugins().filter(|_| playing) else { return };
            let (run, watch) = (hosted.clone(), watch.to_owned());
            self.0.watching.fetch_add(1, Ordering::SeqCst);
            let watching = Watching(self.0.clone());
            let _ = std::thread::Builder::new().name("zlc-pulse-done".into()).spawn(move || {
                let _watching = watching;
                // Ends with its FIRE: a report, or the SAFE that a Stop or the run's end sends.
                let _ = host.tell_watch(&run, &watch, told(board.wait_report(id, None)));
            });
            return;
        }
        let timeout = timeout_seconds.unwrap_or_default().0;
        let _ = std::thread::Builder::new().name("zlc-pulse-wait".into()).spawn(move || reply(match board.wait_report(id, Some(timeout)) {
            Ok(None) => Ok(json!({"timed_out": true})),
            Ok(Some(report)) => match report.failure() {
                None => Ok(json!({"command_id": id, "elapsed_seconds": report.elapsed_seconds, "cursor": report.cursor})),
                Some(failure) => Err(format!("FIRE {id} {failure}")),
            },
            Err(error) => Err(error.message),
        }));
    }

    /// Tell `watch` the attached board's schedule (`now`: at once) and then each change of it, on a
    /// thread of its own: the board says when it changed, nothing asks, and the window's turn is not
    /// in the way. It ends when its run ends, when the board is replaced (the watch is then told the
    /// new one) or when the run no longer hears it.
    fn tell(&self, watch: Watch, now: bool) {
        let Some(host) = self.plugins() else { return };
        let board = lock(&self.0.held).board.clone();
        let (ending, heard) = mpsc::channel();
        if let Some(board) = &board {
            let changed = ending.clone();
            board.on_change(move |_| changed.send(Heard::Changed).is_ok());
        }
        lock(&self.0.watches).push((watch.clone(), ending));
        let board = board.as_ref().map(Arc::downgrade);
        self.0.watching.fetch_add(1, Ordering::SeqCst);
        let watching = Watching(self.0.clone());
        let _ = std::thread::Builder::new().name("zlc-pulse-watch".into()).spawn(move || {
            let _watching = watching;
            let told = |board: Option<&Board>| host.tell_watch(&watch.run, &watch.id, schedule(board, &watch.lane)).is_ok();
            if now && !told(board.as_ref().and_then(std::sync::Weak::upgrade).as_deref()) { return; }
            let Some(board) = board else { return };
            while let Ok(Heard::Changed) = heard.recv() {
                // Changes that came together are told once, as the board now is.
                loop {
                    match heard.try_recv() {
                        Ok(Heard::Changed) => {}
                        Ok(Heard::Ended) => return,
                        Err(_) => break,
                    }
                }
                let Some(board) = board.upgrade() else { return };
                if !told(Some(&*board)) { return; }
            }
        });
    }

    /// End the watches `which` names.
    fn unwatch(&self, which: impl Fn(&Watch) -> bool) {
        lock(&self.0.watches).retain(|(watch, ending)| if which(watch) { let _ = ending.send(Heard::Ended); false } else { true });
    }

    /// A run is over -- its node returned, failed or was stopped, or its process died: its watches
    /// end, and once its last `pulse_run` is in it is let go ([`Self::settle`]).
    fn ended(&self, hosted: &str) {
        self.unwatch(|watch| watch.run == hosted);
        let settle = lock(&self.0.runs).get_mut(hosted).is_some_and(|used| { used.ended = true; used.in_flight == 0 });
        if settle { self.settle(hosted); }
    }

    /// A run let go: its pins go, and a FIRE of its that is not known to be over (a run that ended
    /// without its own Stop) is made SAFE, as each v2 node's finally did.
    fn settle(&self, hosted: &str) {
        let Some(used) = lock(&self.0.runs).remove(hosted) else { return };
        let (board, instance) = { let held = lock(&self.0.held); (held.board.clone(), held.device.as_ref().map(|device| device.instance.clone())) };
        let Some(board) = board else { return };
        let Some(fire) = board.last_fire().filter(|last| Some(last.number) == used.fire && !last.fate.over()).map(|last| last.name()) else { return };
        let (desk, run) = (self.clone(), used.name);
        self.0.safe.run(move || {
            let outcome = match board.safe() {
                Ok(_) => format!("ZLC SAFE after {run}: when it ended, {fire} was not known to be over"),
                Err(error) => format!("ZLC SAFE FAILED after {run}: when it ended, {fire} was not known to be over: {}", error.message),
            };
            if let Some(instance) = instance { (desk.0.post)(PulseEvent::Log { instance, line: stamped(&outcome) }); }
        });
    }
}

pub struct PulseHost {
    pub editor: Editor,
    /// The board's commands, answered off the window's turn; its lanes are the editor's board lanes.
    pub desk: PulseDesk,
    program: Lane,
    preview: Lane,
    files: Lane,
    post: Post,
    safe_actions: SafeActions,
    given: Option<Given>,
    python: Option<PathBuf>,
    session: Arc<Mutex<Option<PlotSession>>>,
    pub dpr: f64,
    preview_busy: bool,
    preview_key: String,
    preview_wanted: bool,
    /// The preview as last drawn, and which drawing it is; and why the pulse has none as it now stands.
    front: Option<(u64, Front)>,
    undrawn: Option<String>,
    frames: u64,
    /// The drawn preview's axes, as panels report theirs.
    axes: Vec<Value>,
    /// Pointer messages for the preview, in order (a newer move replaces an unsent one).
    pointers: std::collections::VecDeque<Value>,
    pointer_busy: bool,
    /// The workbench's record of outside drivers: the session's sequencer is "PulseGUI"'s while
    /// the editor's own pulse plays (v2 `_drive_lease`), so no run may claim it meanwhile.
    pub users: zlc_workbench::DeviceUsers,
    /// What the sequencer device last stated of itself, and the board and revision that was of.
    facts: Value,
    facts_of: Option<(usize, u64, Option<String>)>,
    /// Something the window shows changed since its view was last made.
    dirty: bool,
    /// An editor command's file is being written, and the commands given since: what is saved, and where, is not known before.
    writing: bool,
    waiting: std::collections::VecDeque<Turn>,
    /// What clients' commands set going, each with the request that is answered by how it comes out.
    owed: Vec<(Going, u64)>,
    /// Closing the window: cut once the board's close, begun by `shutdown`, has ended and the last file is written.
    closing: Option<mpsc::Receiver<()>>,
    /// They have.
    closed: bool,
}

/// How a command was answered.
pub enum Handled { Now(Result<Value, String>), Later }

impl PulseHost {
    /// The editor's pulses folder is the workspace's; its value files live beside it (v2 Workspace.prepare made both).
    pub fn new(desk: PulseDesk, post: Post, safe_actions: SafeActions, plugins: Option<PluginHost>, pulses: &Path) -> PulseHost {
        let deployed = Deployed::load().map_err(|error| eprintln!("{}", json!({"type": "pulse-error", "error": error.message}))).ok();
        if let Some(workspace) = pulses.parent() {
            let _ = std::fs::create_dir_all(workspace.join(zlc_pulse::codec::CONFIG_VALUES_DIRECTORY));
            *lock(&desk.0.root) = workspace.to_path_buf();
        }
        desk.set_plugins(plugins);
        let python = zlc_plugin_host::plugin_python().ok();
        PulseHost { editor: Editor::new(deployed, pulses.to_path_buf()), desk, program: Lane::new("pulse-program"),
                    preview: Lane::new("pulse-preview"), files: Lane::new("pulse-files"), post, safe_actions, given: None, python, session: Arc::new(Mutex::new(None)),
                    dpr: 1.0, preview_busy: false, preview_key: String::new(), preview_wanted: false, front: None, undrawn: None, frames: 0,
                    axes: Vec::new(), pointers: Default::default(), pointer_busy: false, users: Default::default(),
                    facts: Value::Null, facts_of: None, dirty: true, writing: false, waiting: Default::default(), owed: Vec::new(), closing: None, closed: false }
    }

    /// The pulse section of a state message: the editor's view plus the preview's frame.
    pub fn state(&mut self) -> Value {
        let _span = crate::trace::span("pulse.state", || json!({}));
        let mut state = self.editor.state();
        state["preview"]["panel"] = json!(PREVIEW_PANEL);
        state["preview"]["frame"] = self.front.as_ref().map_or(Value::Null, |(sequence, front)| json!({"width": front.width, "height": front.height, "sequence": sequence}));
        state["preview"]["axes"] = Value::Array(self.axes.clone());
        state["apparatus_device"] = self.given.as_ref().map_or(Value::Null, |given| json!(given.instance));
        state
    }

    /// What the board does and what of it is the editor's draft (`Editor::facts`), with the apparatus' device it is:
    /// the pulse section of a reader who is not the Pulse Editor's page.
    pub fn facts(&self) -> Value {
        let mut facts = self.editor.facts();
        facts["apparatus_device"] = self.given.as_ref().map_or(Value::Null, |given| json!(given.instance));
        facts
    }

    /// The pulse section when something it shows changed since it was last made: made at most once per change, never for a
    /// reply alone.
    pub fn view(&mut self) -> Option<Value> { std::mem::take(&mut self.dirty).then(|| self.state()) }

    /// A pulse section once it is handed on, to a page that has it now or to none (`told`): [`Editor::recycle`].
    pub fn recycle(&mut self, pulse: &mut Value, told: bool) { self.editor.recycle(pulse, told); }

    /// The apparatus' sequencer device instance, when the board is one.
    pub fn apparatus_device(&self) -> Option<String> { self.given.as_ref().map(|given| given.instance.clone()) }

    /// Run the editor's jobs on their lanes, and answer what has come out; move Stop all's SAFE and the desk with the board.
    pub fn dispatch(&mut self) {
        for (going, came) in self.editor.take_settled() {
            for (_, request) in self.owed.extract_if(.., |(owed, _)| *owed == going) { (self.post)(PulseEvent::Reply { request, result: came.clone() }); }
        }
        // Every editor change ends here: the record is current before any later start is admitted.
        let users = self.given.as_ref().filter(|_| self.editor.drives()).map(|given| (given.instance.clone(), "PulseGUI".to_owned()));
        if let Ok(mut record) = self.users.lock() { *record = users.into_iter().collect(); }
        if let Some(board) = self.editor.take_board_change() {
            self.safe_actions.unregister(SAFE_OUTPUT);
            if let Some(board) = &board {
                let held = board.clone();
                self.safe_actions.register(SAFE_OUTPUT, Arc::new(move || held.stop()().map(|_| ()).map_err(|error| error.message)));
            }
            self.desk.set_board(board);
        }
        if let Some(board) = self.editor.board() { board.set_world(self.desk.world()); }
        for job in self.editor.take_jobs() {
            let post = self.post.clone();
            match job {
                Job::Device { work } => self.desk.device_lane().run(move || post(PulseEvent::Outcome(work()))),
                Job::Safe { work } => self.desk.safe_lane().run(move || post(PulseEvent::Outcome(work()))),
                Job::Program { source, then } => {
                    let python = self.python.clone();
                    self.program.run(move || post(PulseEvent::Outcome(then(run_scan_program(python.as_deref(), &source)))));
                }
            }
        }
        self.refresh_preview();
    }

    /// The status poll: the board asked how it is, and the Subpulse files the open pulse resolves
    /// looked at off the window's turn (a changed one is told as [`PulseEvent::FilesChanged`]).
    pub fn poll(&mut self) {
        self.editor.poll();
        self.dispatch();
        let post = self.post.clone();
        self.files.run(move || if !zlc_pulse::codec::changed_subpulses().is_empty() { post(PulseEvent::FilesChanged) });
    }

    /// A Subpulse file changed on the disk: what the pages show of it is worked out again.
    pub fn files_changed(&mut self) { self.editor.subpulse_files_changed(); self.dirty = true; }

    /// The board changed: the editor asks it again.
    pub fn touched(&mut self) {
        self.desk.noticed();
        self.editor.board_touched();
        self.dispatch();
        self.dirty = true;
    }

    /// A lane's answer to the editor: whether what the window shows may have changed.
    pub fn deliver(&mut self, outcome: Outcome) {
        if self.editor.deliver(outcome) { self.dirty = true; }
        self.dispatch();
    }

    /// The run holding the session's sequencer changed: the editor may (not) drive it now.
    pub fn claimed_by(&mut self, claimant: Option<String>) {
        if self.editor.set_claimed_by(claimant) { self.editor.poll(); self.dispatch(); self.dirty = true; }
    }

    /// Draw the preview again when what it draws changed, from when its page is first shown.
    pub fn refresh_preview(&mut self) {
        if self.editor.page() == zlc_pulse_editor::editor::PREVIEW_PAGE || self.preview_busy || self.front.is_some() { self.draw_preview(); }
    }

    /// Whether the open pulse is still being drawn for a client that asks for its picture, whichever page is shown.
    pub fn drawing(&mut self) -> bool {
        self.draw_preview();
        self.preview_busy
    }

    /// The pulse's picture as last drawn, or why there is none.
    pub fn picture(&self) -> Result<&(u64, Front), String> {
        if self.editor.sequence().is_none() { return Err("No pulse is open: pulse_open".into()); }
        self.undrawn.clone().map_or_else(|| self.front.as_ref().ok_or_else(|| "The pulse is not drawn yet".to_owned()), Err)
    }

    fn draw_preview(&mut self) {
        // What it draws may have changed meanwhile: looked at once it is drawn.
        if self.preview_busy { self.preview_wanted = true; return; }
        let Some(request) = self.editor.preview_request() else { return };
        let (sequence, include_off, pinned) = match request {
            Ok(request) => request,
            Err(message) => {
                self.preview_key.clear();
                self.undrawn = Some(message.clone());
                self.editor.set_preview_status(message, "error");
                self.dirty = true;
                return;
            }
        };
        let key = format!("{:?}|{include_off}|{pinned:?}|{}", zlc_pulse::codec::sequence_to_tree(&sequence).canonical(), self.dpr);
        if key == self.preview_key { return; }
        self.preview_busy = true;
        self.editor.set_preview_status("drawing preview…", "task");
        self.dirty = true;
        let (session, post, dpr) = (self.session.clone(), self.post.clone(), self.dpr);
        self.preview.run(move || {
            let result = (|| -> Result<(Front, String, Vec<Value>), String> {
                let preview = zlc_pulse_editor::timeline::preview_candidate(&sequence, include_off, pinned.as_deref()).map_err(|e| e.message)?;
                let mut held = session.lock().map_err(|_| "preview lost")?;
                let failure = |error: zlc_plot::configuration::error::PlotError| error.to_string();
                match held.as_mut() {
                    None => *held = Some(PlotSession::pulse_timeline(preview.data.clone(), PlotLabels::default(), Some(&preview.size), None, dpr, None,
                                                                    services()).map_err(failure)?),
                    Some(open) => {
                        open.set_device_pixel_ratio(dpr).map_err(failure)?;
                        open.set_size(&preview.size).map_err(failure)?;
                        open.update_pulse(preview.data.clone(), None).map_err(failure)?;
                    }
                }
                let (front, axes) = drawn(held.as_mut().expect("drawn")).map_err(failure)?;
                let words = [zlc_pulse_editor::text::counted(preview.periods, "period"), zlc_pulse_editor::text::counted(preview.rows, "channel"),
                             zlc_pulse_editor::text::readable(preview.total_ns), preview.size.clone()].join(zlc_pulse_editor::text::SEPARATOR);
                Ok((front, words, axes))
            })();
            post(PulseEvent::Preview { result, key });
        });
    }

    /// A preview the lane drew: the front for Pixels, the words for the page.
    pub fn preview_drawn(&mut self, result: Result<(Front, String, Vec<Value>), String>, key: String) -> Option<(u64, Front)> {
        self.preview_busy = false;
        self.dirty = true;
        let drawn = match result {
            Ok((front, words, axes)) => {
                self.preview_key = key;
                self.undrawn = None;
                self.editor.set_preview_status(words, "task");
                Some(self.presented(front, axes))
            }
            Err(error) => {
                self.preview_key = key;
                let why = format!("cannot draw this pulse: {error}");
                self.undrawn = Some(why.clone());
                self.editor.set_preview_status(why, "error");
                None
            }
        };
        if std::mem::take(&mut self.preview_wanted) { self.refresh_preview(); }
        drawn
    }

    fn presented(&mut self, front: Front, axes: Vec<Value>) -> (u64, Front) {
        self.frames += 1;
        self.front = Some((self.frames, front.clone()));
        self.axes = axes;
        self.dirty = true;
        (self.frames, front)
    }

    /// A pointer message on the preview (the page sends it as a panel's,
    /// `panel: "pulse-preview"`): zoom, pan and the selectors of the drawn
    /// timeline, in order on the preview's lane, while the page's Selectors
    /// switch is on (v2 `set_interaction_enabled`; off, the picture takes no
    /// input). A newer move replaces one not yet handled.
    pub fn pointer(&mut self, command: Value) {
        let gesture_end = matches!(command["event"].as_str(), Some("release" | "cancel" | "leave"));
        if !self.editor.preview_selectors() && !gesture_end { return; }
        if self.pointers.back_mut().is_some_and(|last| crate::pointer_queue::merge_scroll(last, &command)) {
            self.next_pointer();
            return;
        }
        if command["event"] == "move" && self.pointers.back().is_some_and(|last| last["event"] == "move") { self.pointers.pop_back(); }
        self.pointers.push_back(command);
        self.next_pointer();
    }

    fn next_pointer(&mut self) {
        if self.pointer_busy { return; }
        let Some(command) = self.pointers.pop_front() else { return };
        self.pointer_busy = true;
        let (session, post) = (self.session.clone(), self.post.clone());
        self.preview.run(move || {
            let result = session.lock().map_err(|_| "preview lost".to_owned()).and_then(|mut held| {
                let Some(open) = held.as_mut() else { return Ok(None) };
                let failure = |error: zlc_plot::configuration::error::PlotError| error.to_string();
                let event = zlc_plot::document::pointer_event(&command, None).map_err(failure)?;
                if !open.raster_pointer_event(&event).map_err(failure)? { return Ok(None); }
                drawn(open).map(Some).map_err(failure)
            });
            post(PulseEvent::Gesture(result));
        });
    }

    /// The lane handled a pointer message: a changed picture goes to Pixels.
    pub fn gestured(&mut self, result: Result<Option<(Front, Vec<Value>)>, String>) -> Option<(u64, Front)> {
        self.pointer_busy = false;
        let presented = match result {
            Ok(Some((front, axes))) => Some(self.presented(front, axes)),
            Ok(None) => None,
            Err(error) => { self.editor.set_preview_status(format!("preview gesture: {error}"), "error"); self.dirty = true; None }
        };
        self.next_pointer();
        presented
    }

    /// `save_preview_image`: the drawn preview as PNG, beside the pulse. The window shows how it goes; a client, whose
    /// command came once the pulse was drawn (`drawing`), is answered with the file.
    fn save_preview(&mut self, path: Option<String>, operator: bool, request: u64) -> Handled {
        self.dirty = true;
        if operator {
            if self.front.is_none() { self.editor.warn("There is no preview to save"); return Handled::Now(Ok(Value::Null)); }
            if self.preview_busy {
                self.editor.set_preview_status("preview is busy; save again when the drawing is ready", "warning");
                return Handled::Now(Ok(Value::Null));
            }
        } else if let Err(why) = self.picture() { return Handled::Now(Err(why)); }
        let name = self.editor.sequence().map_or_else(|| "pulse".to_owned(), |s| if s.name.is_empty() { "pulse".into() } else { s.name.clone() });
        let target = path.map(PathBuf::from).unwrap_or_else(|| tables::unique_path(&PathBuf::from(self.editor.state_folder()), &name, ".png"));
        let (session, post) = (self.session.clone(), self.post.clone());
        self.editor.set_preview_status("saving preview…", "task");
        self.preview.run(move || {
            let result = session.lock().map_err(|_| "preview lost".to_owned()).and_then(|mut held| {
                let bytes = held.as_mut().ok_or("There is no preview to save")?.save_image("png").map_err(|error| error.to_string())?;
                zlc_pulse::codec::atomic_write(&target, &bytes).map_err(|error| error.message)?;
                Ok(target)
            });
            post(PulseEvent::PreviewSaved { request: (!operator).then_some(request), result });
        });
        if operator { Handled::Now(Ok(json!({"accepted": true}))) } else { Handled::Later }
    }

    /// The preview was saved, or not: the Preview page says so, and the operator is told why not in a dialog, a client by
    /// the answer of its command (`request`).
    pub fn preview_saved(&mut self, request: Option<u64>, result: Result<PathBuf, String>) {
        self.dirty = true;
        let result = result.map_err(|error| format!("Cannot save the preview: {error}"));
        match &result {
            Ok(path) => self.editor.set_preview_status(format!("saved {}", path.display()), "task"),
            Err(why) => { self.editor.set_preview_status(why.clone(), "error"); if request.is_none() { self.editor.warn(why.clone()); } }
        }
        if let Some(request) = request { self.answer(request, Handled::Now(result.map(|path| json!({"saved": [path]})))); }
    }

    /// One `pulse_*` command the window or a client of the bus gave (the operator's path already
    /// asked where a file goes: main.rs, dialog.rs). The board's own commands are the desk's, the
    /// others the editor's (`turn`). `claimant`: the run that holds the session's sequencer, if one does.
    pub fn command(&mut self, action: &str, command: &Value, operator: bool, request: u64, claimant: Option<String>) -> Handled {
        self.claimed_by(claimant.clone());
        if self.desk.client(action, command, request, claimant) { return Handled::Later; }
        match action {
            // A look changes nothing: what the last command warned of stays, and no page is told anew.
            "pulse_state" => return Handled::Now(Ok(self.editor.control_state())),
            // v2 save_preview_image: the drawing as it is, beside the pulse under a fresh name (no dialog).
            "pulse_preview" if command["save"].as_bool() == Some(true) => return self.save_preview(command["path"].as_str().map(str::to_owned), operator, request),
            "pulse_ready" => { self.dpr = command["dpr"].as_f64().filter(|dpr| *dpr > 0.0).unwrap_or(1.0); self.dispatch(); return Handled::Now(Ok(Value::Null)); }
            _ => {}
        }
        let args: Map<String, Value> = crate::remote::parameters(command).as_object().cloned().unwrap_or_default();
        self.turn(Turn { action: action.to_owned(), args, operator, request, leave: self.editor.leave() })
    }

    /// A pulse a Figure recorded, opened as an unsaved draft.
    pub fn open_recorded(&mut self, document: String, discard_changes: bool, operator: bool, request: u64) -> Handled {
        let args = Map::from_iter([("document".to_owned(), Value::String(document)), ("discard_changes".to_owned(), Value::Bool(discard_changes))]);
        self.turn(Turn { action: OPEN_RECORDED.to_owned(), args, operator, request, leave: None })
    }

    /// An editor command's turn. One given while a file is being written waits until that is done with, in order, for what
    /// is saved, and where, is not known before; a Stop waits for nothing. One that reads a file is carried out once that
    /// is read, off the window's turn, and those given meanwhile go before it: they are of what is still shown.
    fn turn(&mut self, turn: Turn) -> Handled {
        if self.writing && turn.action != "pulse_stop" { self.waiting.push_back(turn); return Handled::Later; }
        let Some(path) = self.editor.reads(&turn.action, &turn.args) else { return self.edit(turn) };
        let post = self.post.clone();
        self.files.run(move || {
            zlc_pulse::codec::read_ahead(&path);
            post(PulseEvent::Filed(Box::new(Filed::Read(turn, path))));
        });
        Handled::Later
    }

    fn edit(&mut self, turn: Turn) -> Handled {
        let Turn { action, args, operator, request, leave } = turn;
        // Published, the board is the other computer's: nothing here plays it (Stop still makes it safe).
        if drives(&action) && self.given.as_ref().is_some_and(|given| given.published) { return Handled::Now(Err(published_refusal(self.editor.board().map(|board| &**board)))); }
        let answer = if action == OPEN_RECORDED { self.editor.open_recorded(args["document"].as_str().unwrap_or(""), args["discard_changes"] == true, operator) }
                     else { self.editor.command_by(leave, &action, &args, operator) };
        if answer.is_ok() && matches!(action.as_str(), "pulse_fire" | "pulse_hold" | "pulse_step") { self.desk.editor_played(&self.editor.path); }
        self.dirty = true;
        // Selectors off ends a drag in progress (v2 cancelled the active interaction).
        if action == "pulse_preview" && args.get("selectors") == Some(&Value::Bool(false)) { self.pointer(json!({"event": "cancel", "x": 0.0, "y": 0.0})); }
        self.dispatch();
        if let Some(write) = self.editor.take_write() {
            self.writing = true;
            let post = self.post.clone();
            self.files.run(move || {
                let result = zlc_pulse::codec::write_file(&write.path, &write.bytes).map_err(|error| format!("{}: {}", write.path.display(), error.message));
                post(PulseEvent::Filed(Box::new(Filed::Written { request, write, result })));
            });
            return Handled::Later;
        }
        // The window shows what its command set going as it goes; a client is answered by how it came out (`deliver`).
        let Some(going) = self.editor.begun().filter(|_| !operator) else { return Handled::Now(answer) };
        self.owed.push((going, request));
        Handled::Later
    }

    /// The files' lane is done with an editor command's file: that command goes on, and after a writing those that waited.
    pub fn filed(&mut self, filed: Filed) {
        match filed {
            Filed::Read(turn, path) => {
                // While another file is being written it waits for that, and reads its own again then.
                let (request, handled) = (turn.request, if self.writing { self.turn(turn) } else { self.edit(turn) });
                zlc_pulse::codec::forget_read_ahead(&path);
                self.answer(request, handled);
            }
            Filed::Written { request, write, result } => {
                self.writing = false;
                let answer = self.editor.written(write, result);
                self.dirty = true;
                self.dispatch();
                self.answer(request, Handled::Now(answer));
            }
        }
        while !self.writing && let Some(turn) = self.waiting.pop_front() {
            let (request, handled) = (turn.request, self.turn(turn));
            self.answer(request, handled);
        }
    }

    /// The answer of a command that waited, if it has one now.
    fn answer(&self, request: u64, handled: Handled) {
        if let Handled::Now(result) = handled { (self.post)(PulseEvent::Reply { request, result }); }
    }

    // ------------------------------------------------------------- native devices
    /// The apparatus opens a sequencer device: on the device lane.
    pub fn open_device(&mut self, instance: &str, type_id: &str, parameters: &Value, context: &Value) {
        let post = self.post.clone();
        if let Some(given) = &self.given {
            post(PulseEvent::Opened { instance: instance.to_owned(), result: Err(format!("the pulse board is already attached as {}", given.instance)), took: Duration::ZERO,
                                      faults: Vec::new() });
            return;
        }
        let (instance, type_id, parameters) = (instance.to_owned(), type_id.to_owned(), parameters.clone());
        let world = (type_id == "sequencer.virtual").then(|| (self.desk.plugins(), world_instance(&instance), context["simulation"].clone()));
        self.desk.device_lane().run(move || {
            let began = std::time::Instant::now();
            let watch = zlc_pulse::serial::FaultWatch::start();
            // The world opens first: a virtual board without one would play into nothing.
            if let Some((plugins, name, group)) = &world {
                let opened = plugins.as_ref().ok_or_else(|| "the virtual sequencer needs the plugin host for its world".to_owned())
                    .and_then(|host| host.open(name, "simulation.board", json!({}), if group.is_object() { group.clone() } else { json!({}) })
                        .map_err(|error| format!("its world side: {error}")));
                if let Err(error) = opened { post(PulseEvent::Opened { instance, result: Err(error), took: began.elapsed(), faults: Vec::new() }); return; }
            }
            let (told, name) = (post.clone(), instance.clone());
            let heard = Box::new(move |said| told(match said {
                Said::Narration(line) => PulseEvent::Log { instance: name.clone(), line },
                Said::Owner(owner) => PulseEvent::Owner { instance: name.clone(), owner },
            }));
            let result = open_device(&type_id, &parameters, heard);
            if let Some(line) = result.as_ref().ok().and_then(|(board, _)| connected_line(board)) { post(PulseEvent::Log { instance: instance.clone(), line }); }
            if result.is_err() { if let Some((Some(host), name, _)) = &world { let _ = host.close(name); } }
            post(PulseEvent::Opened { instance, result, took: began.elapsed(), faults: serial_faults(&watch) });
        });
    }

    /// The open finished: the editor shows the session's board, locked, under the device's
    /// `label` (v2 set_device_label: its role).
    pub fn device_opened(&mut self, instance: &str, label: &str, result: Result<(Arc<Board>, Option<Served>), String>) -> Result<Value, String> {
        let (board, child) = result?;
        if self.given.is_some() { let _ = board.close(); return Err("the pulse board is already attached".into()); }
        let description = board.description().clone();
        let world = (board.is_virtual() && self.desk.plugins().is_some()).then(|| world_instance(instance));
        self.desk.set_device(Some(Device { instance: instance.to_owned(), world: world.clone(), published: false }));
        self.given = Some(Given { instance: instance.to_owned(), child, published: false, world, holder: Holder::Here });
        self.editor.attach_given(board, label);
        // The desk takes the board here; each watch is then told this one's schedule, then its changes.
        self.dispatch();
        self.dirty = true;
        // `snapshot`: it reports its state for the bench a Start records (`bench_snapshot`).
        let facts = self.device_facts().map_or(Value::Null, |(_, facts)| facts);
        let board = self.editor.board().map(|b| b.name().to_owned());
        // What the board says of itself (PLUGIN_PROTOCOL `device_info`), from the description its open read:
        // which board, the protocol it speaks, and the build its layout and target fingerprints name.
        let mut info = json!({"board": board, "board_protocol": zlc_pulse::wire::LAYOUT_STRUCT_VERSION, "clock_hz": description.clock_hz,
            "layout_fingerprint": format!("{:08x}", description.layout_fingerprint()), "target_abi_fingerprint": description.target.abi_fingerprint()});
        // The board on this computer: the transport its server took, and what its probe tried.
        let served = self.given.as_ref().and_then(|given| given.child.as_ref());
        if let Some(served) = served {
            info["transport"] = json!(transport_taken(&served.ready));
            let attempts = probe_attempts(&served.ready);
            if !attempts.is_empty() { info["probe"] = json!(attempts.join("; ")); }
        }
        Ok(json!({"board": board, "ports": description.target.ports.len(), "clock_hz": description.clock_hz, "snapshot": true, "facts": facts,
                  "device_info": info, "note": served.and_then(|served| transport_note(&served.backend, &served.ready))}))
    }

    /// What the apparatus' sequencer states of itself, when it differs from what was last said: its
    /// trigger lanes -- `{trigger_lanes: [{lane, port, label, frames}], held_by}`, `frames` how often the
    /// lane rises in one shot of what the board holds, null while it holds nothing; `held_by` who holds
    /// the board while it is not this application's ([`Holder`]), else null. Worked out when the board
    /// changes what it holds or who holds it, not at every turn; the workbench is told (`Event::Facts`)
    /// and asks its drafts again.
    pub fn device_facts(&mut self) -> Option<(String, Value)> {
        let given = self.given.as_ref()?;
        let (instance, held_by) = (given.instance.clone(), given.holder.held_by());
        let board = self.editor.board()?.clone();
        let key = (std::sync::Arc::as_ptr(&board) as usize, board.revision(), held_by.clone());
        if self.facts_of.as_ref() == Some(&key) { return None; }
        self.facts_of = Some(key);
        let counts = board.trigger_counts().ok().and_then(|(_, counts)| counts);
        let lanes: Vec<Value> = board.trigger_lanes().into_iter().enumerate().map(|(at, (lane, port, label))| json!({
            "lane": lane, "port": port, "label": label, "frames": counts.as_ref().and_then(|counts| counts.get(at).copied())})).collect();
        let facts = json!({"trigger_lanes": lanes, "held_by": held_by});
        if self.facts == facts { return None; }
        self.facts = facts.clone();
        Some((instance, facts))
    }

    /// The apparatus board's `snapshot`, read off the window's turn (a pulse server's client waits
    /// behind a LOAD) and given up after `wait`: the work to run on a thread of its own.
    pub fn bench_snapshot(&self, wait: Duration) -> impl FnOnce() -> Result<Value, String> + Send + 'static {
        let board = self.given.as_ref().and(self.editor.board().cloned());
        move || {
            let board = board.ok_or("no pulse board is attached")?;
            let (sender, answer) = mpsc::channel();
            std::thread::Builder::new().name("zlc-pulse-bench".into()).spawn(move || { let _ = sender.send(bench_entry(&board)); })
                .map_err(|error| error.to_string())?;
            answer.recv_timeout(wait).unwrap_or_else(|_| Err(format!("the pulse board did not answer within {} s", wait.as_secs())))
        }
    }

    pub fn close_device(&mut self, instance: &str) {
        let post = self.post.clone();
        if self.given.as_ref().is_none_or(|given| given.instance != instance) {
            post(PulseEvent::Closed { instance: instance.to_owned(), error: None });
            return;
        }
        self.let_go(instance, true);
    }

    /// Lost is the board's device (its computer is gone), or the world side of the virtual one, which is that device lost and
    /// is named so (the workbench holds the device failed): the editor lets the board go, nobody is told it closed.
    pub fn lose_device(&mut self, instance: &mut String) {
        let Some(given) = self.given.as_ref().filter(|given| given.instance == *instance || given.world.as_ref() == Some(instance)) else { return };
        *instance = given.instance.clone();
        self.let_go(instance, false);
    }

    fn let_go(&mut self, instance: &str, closed: bool) {
        let post = self.post.clone();
        let given = self.given.take().expect("checked");
        let board = self.editor.board().cloned();
        // A Stop, whatever the board's lane is at; that this did not make it safe its close says, in its turn there.
        if let Some(board) = &board {
            board.let_go();
            let safe = board.stop();
            self.desk.safe_lane().run(move || { let _ = safe(); });
        }
        self.desk.set_device(None);
        self.editor.detach_given();
        // No board: each watch is told nothing is held any more.
        self.dispatch();
        self.dirty = true;
        let instance = instance.to_owned();
        let plugins = self.desk.plugins();
        self.desk.device_lane().run(move || {
            let (left, error) = match board.map_or(Ok(()), |board| board.close()) {
                // Its connection had gone, and the device is let go all the same, or nobody is told how it closed: what may
                // still play there is said here.
                Err(error) if !closed || error.kind == zlc_pulse::Kind::Connection => (Some(error.message), None),
                done => (None, done.err().map(|error| error.message)),
            };
            if let Some(left) = left { post(PulseEvent::Log { instance: instance.clone(), line: stamped(&format!("ZLC CLOSED: {left}")) }); }
            if let Some(served) = given.child { served.end(); }
            if let (Some(host), Some(world)) = (plugins, &given.world) { let _ = host.close(world); }
            if closed { post(PulseEvent::Closed { instance, error }); }
        });
    }

    /// Closing the window: SAFE, then let every connection go -- on the board's SAFE lane, as Stop
    /// all's SAFE is, never on the window's turn, which goes on meanwhile (the runs it stops end and
    /// are answered). Each step is bounded as it always was (the board's own call, the local
    /// server's end). A file being written is written; the requests of the commands that waited for it are given back, as they
    /// come about no more. [`PulseEvent::ShutDown`] says that either is done, [`PulseHost::shut_down`] reads it.
    pub fn shutdown(&mut self) -> Vec<u64> {
        if self.closing.is_some() || self.closed { return Vec::new(); }
        let board = self.editor.board().cloned();
        if let Some(board) = &board { board.let_go(); }
        let served = self.given.take().and_then(|mut given| given.child.take());
        self.safe_actions.unregister(SAFE_OUTPUT);
        let (done, closing) = mpsc::channel::<()>();
        self.closing = Some(closing);
        let (written, post) = (done.clone(), self.post.clone());
        self.files.run(move || { drop(written); post(PulseEvent::ShutDown); });
        let post = self.post.clone();
        self.desk.safe_lane().run(move || {
            if let Some(board) = board { let _ = board.close(); }
            if let Some(served) = served { served.end(); }
            drop(done);
            post(PulseEvent::ShutDown);
        });
        self.waiting.drain(..).map(|turn| turn.request).collect()
    }

    /// Whether what [`PulseHost::shutdown`] began has ended.
    pub fn shut_down(&mut self) -> bool {
        if self.closing.as_ref().is_some_and(|closing| !matches!(closing.try_recv(), Err(mpsc::TryRecvError::Empty))) {
            self.closing = None;
            self.closed = true;
        }
        self.closed
    }

    /// The application ends: what [`PulseHost::shutdown`] began is waited for, so the board is SAFE
    /// and the last file written before the process goes, whichever way it ends.
    pub fn await_shutdown(&mut self) {
        if let Some(closing) = self.closing.take() { let _ = closing.recv(); self.closed = true; }
    }

    /// Remote on/off for the board on this computer (v2: a local pulse board's
    /// own server admits peers while published). Off drops the other computer
    /// (its server drives the board SAFE) and this application takes it back.
    /// Answers what the fabric announces: the board's server port.
    pub fn admit_peers(&mut self, instance: &str, published: bool) -> Result<u16, String> {
        use std::io::Write;
        let given = self.given.as_mut().filter(|given| given.instance == instance).ok_or_else(|| format!("{instance} is not the open pulse board"))?;
        let served = given.child.as_mut().ok_or_else(|| format!("{instance} is not a board plugged into this computer: other computers reach it at its own pulse server"))?;
        let control = served.control.as_mut().ok_or("the local pulse server no longer listens to this application")?;
        control.write_all(if published { b"admit\n" } else { b"refuse\n" }).and_then(|()| control.flush())
            .map_err(|error| format!("the local pulse server did not take the change: {error}"))?;
        given.published = published;
        let port = served.port;
        self.desk.set_published(published);
        // Remote off takes the board back (the rejoin below): it is this application's again from here, whoever held it.
        if !published && given.holder != Holder::Here {
            given.holder = Holder::Here;
            (self.post)(PulseEvent::Log { instance: instance.to_owned(), line: stamped(&format!("{} (Remote withdrawn)", Holder::Here.line(false))) });
            self.dirty = true;
        }
        if !published {
            if let Some(board) = self.editor.board().cloned() {
                let (desk, post, instance) = (self.desk.clone(), self.post.clone(), instance.to_owned());
                self.desk.device_lane().run(move || {
                    if let Err(error) = board.rejoin() { post(PulseEvent::Log { instance, line: stamped(&format!("ZLC REJOIN FAILED: {}", error.message)) }); }
                    desk.notice();
                });
            }
        }
        Ok(port)
    }

    /// The local pulse server says who owns its board now ([`Holder`]): this application's client
    /// (its own end of the command lane), another client, or nobody. A change is applied to the
    /// board's client (it sends nothing while the board is not this application's), said in the
    /// device's log and stated as the device's `held_by` fact; the editor asks the board again.
    pub fn owner_changed(&mut self, instance: &str, owner: Option<String>) {
        let Some(board) = self.editor.board().cloned() else { return };
        let Some(given) = self.given.as_mut().filter(|given| given.instance == instance) else { return };
        let here = owner.as_deref().and_then(|owner| owner.parse::<std::net::SocketAddr>().ok()).is_some_and(|owner| Some(owner) == board.client_address());
        let holder = match (&owner, &given.holder) {
            (Some(_), _) if here => Holder::Here,
            (Some(owner), _) => Holder::Elsewhere(holder_name(owner)),
            // The other client let it go: nobody holds it, and nothing here takes it unasked.
            (None, Holder::Elsewhere(who)) => Holder::Released(who.clone()),
            // Nobody between this application's own connections (its rejoin), or still nobody.
            (None, holder) => holder.clone(),
        };
        if holder == given.holder { return; }
        board.hold_elsewhere(holder.refusal(given.published));
        (self.post)(PulseEvent::Log { instance: instance.to_owned(), line: stamped(&holder.line(given.published)) });
        given.holder = holder;
        self.dirty = true;
        self.desk.notice();
    }
}

/// `pulse_schedule` of `board` (none attached: nothing held, nothing played).
fn schedule(board: Option<&Board>, lane: &str) -> Result<Value, String> {
    match board {
        None => Ok(json!({"revision": 0, "state": "none", "lane": lane, "points": []})),
        Some(board) => board.trigger_schedule(lane).map(|schedule| to_value(&schedule)).map_err(|error| error.message),
    }
}

/// The preview's front and its axes, as panels report theirs.
fn drawn(session: &mut PlotSession) -> zlc_plot::configuration::error::Result<(Front, Vec<Value>)> {
    let front = session.rgba()?;
    let axes = session.raster_axes_snapshot()?.iter().map(zlc_plot::document::axis_wire).collect();
    Ok((front, axes))
}

pub(crate) fn services() -> SessionServices {
    SessionServices { renderers: Arc::new(NativeRendererFactory), fit: Arc::new(EngineFitLayer::new(Arc::new(FitEngine::default()))),
                      defaults: Arc::new(Defaults::default()), registry: None, interaction: InteractionDefaults::default() }
}

/// `{field_id: [number, unit]}` as the catalogue checked it.
fn api_values(values: &Value) -> Vec<(String, (f64, String))> {
    values.as_object().map(|values| values.iter().filter_map(|(key, pair)| {
        Some((key.clone(), (pair.get(0)?.as_f64()?, pair.get(1)?.as_str()?.to_owned())))
    }).collect()).unwrap_or_default()
}

fn strings(items: &Value) -> Vec<String> { items.as_array().map(|items| items.iter().filter_map(|item| item.as_str().map(str::to_owned)).collect()).unwrap_or_default() }

fn rows(rows: &Value) -> Vec<Vec<f64>> {
    rows.as_array().map(|rows| rows.iter().map(|row| row.as_array().map(|row| row.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()).collect())
        .unwrap_or_default()
}

/// The operator's scan program, run by the science interpreter with a memory
/// cap and a deadline: whatever it leaves in `scan_table`, as JSON.
const SCAN_RUNNER: &str = r#"
import json, sys
source = sys.stdin.read()
namespace = {}
exec(compile(source, "<scan program>", "exec"), namespace)
table = namespace.get("scan_table")
if table is None:
    print(json.dumps({"none": True}))
elif isinstance(table, dict):
    import numpy as np
    print(json.dumps({"columns": [[str(k), np.asarray(v, dtype=float).reshape(-1).tolist()] for k, v in table.items()]}))
else:
    import numpy as np
    rows = np.asarray(table, dtype=float)
    if rows.ndim == 1:
        rows = rows.reshape(-1, 1)
    if rows.ndim != 2:
        raise ValueError("scan_table must be two-dimensional: one row per point, one column per Scan field")
    print(json.dumps({"rows": rows.tolist()}))
"#;

fn run_scan_program(python: Option<&Path>, source: &str) -> Result<Option<ScanTable>, String> {
    use std::io::{Read, Write};
    let python = python.ok_or_else(|| format!("{} (scan programs run in it)", zlc_plugin_host::NOT_INSTALLED))?;
    // Run as the plugin processes are (no -I: the same packages, user site and PYTHONPATH; no
    // PYTHONHOME; the base installation's DLLs and the thread policy); a console program, given no
    // console window (this application has none).
    let job = zlc_core::process::Job::new(Some(2048)).map_err(|error| format!("the scan program's job: {error}"))?;
    let mut child = job.spawn(std::process::Command::new(python).env_remove("PYTHONHOME").envs(zlc_plugin_host::plugin_environment(python)).args(["-c", SCAN_RUNNER])
        .stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped()),
        windows_sys::Win32::System::Threading::CREATE_NO_WINDOW).map_err(|error| error.to_string())?;
    // Read as it is said: a program that says more than a pipe holds would wait for its reader.
    fn whole(stream: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<String> {
        std::thread::spawn(move || {
            let mut said = Vec::new();
            if let Some(mut stream) = stream { let _ = stream.read_to_end(&mut said); }
            String::from_utf8_lossy(&said).into_owned()
        })
    }
    let (out, err) = (whole(child.stdout.take()), whole(child.stderr.take()));
    if let Some(mut stdin) = child.stdin.take() { let _ = stdin.write_all(source.as_bytes()); }
    let deadline = std::time::Instant::now() + Duration::from_secs(120);
    let status = loop {
        if let Some(status) = child.try_wait().map_err(|error| error.to_string())? { break status; }
        if std::time::Instant::now() > deadline { let _ = child.kill(); return Err("the scan program ran longer than 120 s and was stopped".into()); }
        std::thread::sleep(Duration::from_millis(20));
    };
    drop(job);
    let (out, err) = (out.join().unwrap_or_default(), err.join().unwrap_or_default());
    if !status.success() {
        let last = err.lines().rev().find(|line| !line.trim().is_empty()).unwrap_or("the interpreter failed").trim().to_owned();
        return Err(last);
    }
    let answer: Value = serde_json::from_str(out.lines().last().unwrap_or("")).map_err(|error| format!("the scan program's table: {error}"))?;
    if answer.get("none").is_some() { return Ok(None); }
    if let Some(rows) = answer.get("rows").and_then(Value::as_array) {
        return Ok(Some(ScanTable::Rows(rows.iter().map(|row| row.as_array().into_iter().flatten().filter_map(Value::as_f64).collect()).collect())));
    }
    let columns = answer.get("columns").and_then(Value::as_array).ok_or("the scan program's table is neither rows nor columns")?;
    Ok(Some(ScanTable::Columns(columns.iter().filter_map(|pair| Some((pair[0].as_str()?.to_owned(),
        pair[1].as_array()?.iter().filter_map(Value::as_f64).collect()))).collect())))
}

/// `sequencer.local`: the plugged-in board served by `zlc-pulse-server` on
/// this machine (the server owns the hardware, as v2's local service did);
/// the board is its loopback client. Other computers are admitted only while
/// the operator has Remote on for it (v2 `admit_peers`), told on its stdin.
/// `heard` takes what the server says besides how it came up ([`Said`]): each change of its board's
/// owner, and every other line as v2's device log wrote it (`[HH:MM:SS] ZLC <event> ...`).
fn serve_locally(parameters: &Value, heard: Box<dyn Fn(Said) + Send>) -> Result<(Arc<Board>, Served), String> {
    let server = std::env::current_exe().map_err(|error| error.to_string())?.with_file_name("zlc-pulse-server.exe");
    if !server.is_file() { return Err(format!("{} is not built", server.display())); }
    let (backend, arguments) = server_arguments(parameters)?;
    // A console program, given no console window; its errors go where this application's go.
    let job = zlc_core::process::Job::new(None).map_err(|error| format!("the local pulse server's job: {error}"))?;
    let mut child = job.spawn(std::process::Command::new(&server).args(&arguments).stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::inherit()),
        windows_sys::Win32::System::Threading::CREATE_NO_WINDOW).map_err(|error| error.to_string())?;
    let control = child.stdin.take();
    let stdout = child.stdout.take().ok_or("no server output")?;
    let (found, said) = mpsc::channel::<Result<Value, String>>();
    std::thread::spawn(move || {
        for line in zlc_core::process::lines(stdout) {
            let record: Value = serde_json::from_str(&line).unwrap_or_default();
            if record["type"] != "pulse-server" { heard(server_said(&line, &record)); continue; }
            // Its one line on how it came up (zlc-pulse-server): ready, with the transport it took, or why it could not.
            // The ports it could not open are this open's, as if met here.
            for fault in zlc_workbench::SerialFault::listed(record.get("serial_faults")) { zlc_pulse::serial::told(&fault.port, &fault.error); }
            let _ = found.send(record["error"].as_str().map_or(Ok(record.clone()), |error| Err(error.to_owned())));
        }
    });
    // A JTAG board waits for Vivado to come up and open its target first.
    let startup = if matches!(backend, "uart" | "memory") { Duration::ZERO } else { zlc_pulse::axi::STARTUP_TIMEOUT };
    let ended = |mut child: std::process::Child, error: String| { let _ = child.kill(); let _ = child.wait(); Err(error) };
    let (ready, port) = match said.recv_timeout(Duration::from_secs(60) + startup) {
        Ok(Ok(ready)) => match ready["port"].as_u64().and_then(|port| u16::try_from(port).ok()) {
            Some(port) => (ready, port),
            None => return ended(child, format!("the local pulse server said it was ready without a port: {ready}")),
        },
        // Its own words, typed as it raised them.
        Ok(Err(error)) => return ended(child, error),
        Err(_) => return ended(child, "the local pulse server did not start (see its log)".into()),
    };
    let asked = parameters["backend"].as_str().unwrap_or("auto").to_owned();
    match Board::remote("127.0.0.1", port) {
        Ok(board) => Ok((board, Served { child, port, control, backend: asked, ready, _job: job })),
        Err(error) => ended(child, error.message),
    }
}

/// Each serial port that would not open while `watch` was held, as the workbench is told them.
pub fn serial_faults(watch: &zlc_pulse::serial::FaultWatch) -> Vec<zlc_workbench::SerialFault> {
    watch.met().into_iter().map(|failure| zlc_workbench::SerialFault { port: zlc_pulse::serial::com_name(&failure.port), error: failure.error }).collect()
}

/// The local server's backend and command line for a row. It never probes a port: Init found
/// the board's UART first (`resolve`), so `auto` with none found is its JTAG cable, `uart`
/// without a port is refused, and a port the row names is the only one it opens.
fn server_arguments(parameters: &Value) -> Result<(&str, Vec<String>), String> {
    let port = parameters["uart_port"].as_str().map(str::trim).filter(|port| !port.is_empty());
    let backend = match (parameters["backend"].as_str().unwrap_or("auto"), port) {
        ("auto", None) => "jtag-axi",
        ("uart", None) => return Err("no UART port: Init finds it, or set one".into()),
        (backend, _) => backend,
    };
    let mut arguments = vec!["--host".to_owned(), zlc_fabric::bind_address(), "--admission".to_owned(), "stdin".to_owned(),
                             "--backend".to_owned(), backend.to_owned(), "--port".to_owned(), parameters["port"].as_u64().unwrap_or(0).to_string()];
    if let Some(port) = port { arguments.extend(["--uart-port".to_owned(), port.to_owned()]); }
    Ok((backend, arguments))
}

/// How long the local board's UART is looked for on Init: what its server's start was given for the same probe.
pub const RESOLVE_WAIT: Duration = Duration::from_secs(60);

/// `resolve` of the local board (`sequencer.local`) before it opens: its UART port, looked for on
/// the free ports only (a bound one -- an IMU's COM3 -- is never opened) with the server's own
/// handshake, against the deployed config its server loads. A JTAG or memory board has nothing to
/// find; `auto` with no UART answering finds nothing (a row without a port then opens over JTAG),
/// and `uart` fails with what it tried.
pub fn resolve(type_id: &str, parameters: &Value, excluded: &[String], wait: Duration) -> Result<Value, String> {
    if type_id != "sequencer.local" { return Err(format!("{type_id} finds nothing before it opens")); }
    let backend = parameters["backend"].as_str().unwrap_or("auto").to_owned();
    if matches!(backend.as_str(), "jtag-axi" | "memory") { return Ok(json!({"found": {}, "note": ""})); }
    let bound: Vec<String> = excluded.iter().filter_map(|resource| resource.strip_prefix("serial:")).map(str::to_owned).collect();
    let (sender, answer) = mpsc::channel();
    std::thread::Builder::new().name("zlc-pulse-probe".into()).spawn(move || {
        let (free, passed) = zlc_pulse::serial::free_ports(&zlc_pulse::serial::list_com_ports(), &bound);
        let probed = (|| -> zlc_pulse::Result<_> {
            let found = zlc_pulse::wire::load_streamer_config(None)?;
            let source = found.source.clone().ok_or_else(|| zlc_pulse::Error::new(zlc_pulse::Kind::Value, format!("no deployed streamer config: {}", found.warnings.join("; "))))?;
            let config = zlc_pulse::wire::require_streamer_config(&source)?;
            let target = zlc_pulse::manifest::target_from_config(&config, None, None)?;
            Ok(zlc_pulse::serial::find_board_uart(&free, config.uart_baud, config.params, config.clock_hz, &target))
        })();
        let _ = sender.send(probed.map(|(port, attempts)| (port, attempts, passed)).map_err(|error| error.message));
    }).map_err(|error| error.to_string())?;
    let (port, attempts, passed) = answer.recv_timeout(wait).unwrap_or_else(|_| Err(format!("its UART was not found within {} s", wait.as_secs())))?;
    // What it tried (the one taken aside) and what it passed over, as the line says them.
    let mut said: Vec<String> = Vec::new();
    let tried: Vec<String> = attempts.iter().filter(|attempt| Some(&attempt.port) != port.as_ref()).map(ToString::to_string).collect();
    if !tried.is_empty() { said.push(format!("tried {}", tried.join("; "))); }
    if !passed.is_empty() { said.push(format!("passed over {}: bound", passed.join(", "))); }
    let context = if said.is_empty() { String::new() } else { format!(" ({})", said.join("; ")) };
    match port {
        Some(port) => Ok(json!({"found": {"uart_port": port}, "note": format!("board UART found on {port}{context}")})),
        None if backend == "uart" => Err(format!("no board UART on the free ports{}", if context.is_empty() { " (no COM port is free)".to_owned() } else { context })),
        None => Ok(json!({"found": {}, "note": format!("no board UART on the free ports{context}")})),
    }
}

/// What the local pulse server says on its stdout besides how it came up.
enum Said { Narration(String), Owner(Option<String>) }

/// A server stdout line and the `record` it is (null when it is none): a change of its board's owner
/// (`{"type":"pulse-owner","owner":...}`), or narration, whatever it says, as a device log line at this computer's
/// local time in place of the server's own stamp.
fn server_said(line: &str, record: &Value) -> Said {
    if record["type"] == "pulse-owner" { return Said::Owner(record["owner"].as_str().map(str::to_owned)); }
    let stamp = line.strip_prefix('[').and_then(|line| line.split_once("] ")).filter(|(stamp, _)| stamp.parse::<f64>().is_ok());
    Said::Narration(stamped(stamp.map_or(line, |(_, said)| said)))
}

/// `message` as a device log line: stamped with the local time.
fn stamped(message: &str) -> String {
    let mut time = unsafe { std::mem::zeroed::<windows_sys::Win32::Foundation::SYSTEMTIME>() };
    unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut time) };
    format!("[{:02}:{:02}:{:02}] {message}", time.wHour, time.wMinute, time.wSecond)
}

/// The line a board reached over a pulse server leaves in its device log once connected: where,
/// which protocol, and the fingerprints its description proved. None for the virtual board.
fn connected_line(board: &Board) -> Option<String> {
    if board.is_virtual() { return None; }
    let description = board.description();
    Some(stamped(&format!("ZLC CONNECTED {} (pulse server, board protocol v{}): clock {} Hz, layout fingerprint {:08x}, target ABI fingerprint {}",
        board.name(), zlc_pulse::wire::LAYOUT_STRUCT_VERSION, description.clock_hz, description.layout_fingerprint(), description.target.abi_fingerprint())))
}

fn open_device(type_id: &str, parameters: &Value, heard: Box<dyn Fn(Said) + Send>) -> Result<(Arc<Board>, Option<Served>), String> {
    let (board, child) = match type_id {
        "sequencer.virtual" => (Board::virtual_board(None).map_err(|error| error.message)?, None),
        "sequencer.hardware" => (Board::remote(parameters["host"].as_str().unwrap_or("127.0.0.1"),
                                               parameters["port"].as_u64().unwrap_or(zlc_pulse::remote::DEFAULT_PORT.into()) as u16)
                                     .map_err(|error| error.message)?, None),
        "sequencer.local" => { let (board, child) = serve_locally(parameters, heard)?; (board, Some(child)) }
        other => return Err(format!("{other} is not a native sequencer type")),
    };
    if let Some(path) = parameters["config_file"].as_str().filter(|path| !path.trim().is_empty()) {
        if let Err(error) = board.config().load_file(Some(Path::new(path.trim()))) { let _ = board.close(); return Err(error.message); }
    }
    Ok((board, child))
}

/// What the board on this computer is announced as (v2 _announce_local): other computers open it there.
pub const ANNOUNCED_AS: &str = "sequencer.hardware";

/// The board's entry in the bench a Start records (PLUGIN_PROTOCOL §5 `snapshot`): whether it is
/// loaded and firing, the loaded program's digest, and what an archive keeps of it (v2
/// `sequencer_archive_snapshot`: the board's facts, its state, the program and its pulse).
fn bench_entry(board: &Board) -> Result<Value, String> {
    let state = board.snapshot().map_err(|error| error.message)?;
    let applied = board.applied().map_err(|error| error.message)?;
    let kept = applied.as_ref().map(|applied| zlc_pulse::board::archive_snapshot(board, applied)).transpose().map_err(|error| error.message)?;
    let flag = |key: &str| state.get(key).and_then(Json::as_bool).unwrap_or(false);
    Ok(json!({"loaded": flag("loaded"), "firing": flag("firing"), "digest": applied.as_ref().map(|applied| applied.program.digest()),
              "snapshot": kept.as_ref().map(to_value)}))
}

/// The native device types as the workbench reads descriptors.
pub fn device_descriptors() -> Vec<Value> {
    let config_file = json!({"name": "config_file", "type": "str", "label": "Config file (optional)", "default": "",
                             "file_filter": "Pulse Config (*.json)",
                             "description": "a zlc.pulse.config_values file the board compiles Config fields against"});
    let output = json!([{"name": "sequence"}]);
    // One sequencer family, as v2's Device Manager offered it; the virtual board shares the
    // simulated world (the simulation settings reach it like every simulated device).
    let common = |type_id: &str, label: &str, description: &str, simulation: bool, parameters: Value| json!({
        "type_id": type_id, "kind": "device", "family": "sequencer", "label": label, "description": description, "module": "zlc_pulse (native)",
        "simulation": simulation, "capabilities": ["sequencer.streamer", "trigger.source"], "parameters": parameters, "physical_outputs": output, "commands": [],
        "addable": true});
    let mut types = vec![
        common("sequencer.virtual", "Virtual sequencer", "The pulse board's memory twin, played at wall time into the simulated world \
                (simulation.board): the virtual apparatus' sequencer.", true, json!([config_file])),
        common("sequencer.hardware", "Pulse server", "The real pulse board, reached over the network through the pulse server that owns it.",
               false, json!([{"name": "host", "type": "str", "label": "Pulse server host", "default": "127.0.0.1"},
                                   {"name": "port", "type": "int", "label": "Pulse server port", "default": zlc_pulse::remote::DEFAULT_PORT, "minimum": 1, "maximum": 65535},
                                   config_file])),
        common("sequencer.local", "Pulse board on this computer", "The board plugged into this computer, served here by zlc-pulse-server \
                (its UART, or its JTAG cable through a resident Vivado); this bench is its loopback client.", false,
               json!([{"name": "backend", "type": "choice", "label": "Board transport", "default": "auto",
                       "choices": [{"value": "auto", "label": "Auto (UART, else JTAG)"}, {"value": "uart", "label": "UART"},
                                   {"value": "jtag-axi", "label": "JTAG-to-AXI (Vivado)"}, {"value": "memory", "label": "Memory mock (no hardware)"}]},
                      {"name": "uart_port", "type": "str", "label": "UART port", "default": "", "blank_label": "found on Init"},
                      {"name": "port", "type": "int", "label": "Serve on port", "default": zlc_pulse::remote::DEFAULT_PORT, "minimum": 1, "maximum": 65535},
                      config_file])),
    ];
    // The local board binds its UART, which Init finds when the row leaves it blank (`resolve`):
    // no other row, scan or resolve touches it, and its server never probes for it.
    for item in &mut types {
        if item["type_id"] == "sequencer.local" {
            (item["announces"], item["resources"], item["queries"]) = (json!(ANNOUNCED_AS), json!(["serial:{uart_port}"]), json!(["resolve"]));
        }
    }
    // The board a row names (v2 pulse_board_identity): one pulse server serves one board, here or reached over the network.
    for (type_id, identity) in [("sequencer.hardware", "pulse-server:{host}:{port}"), ("sequencer.local", "pulse-server:127.0.0.1:{port}")] {
        if let Some(item) = types.iter_mut().find(|item| item["type_id"] == type_id) { item["identity"] = json!(identity); }
    }
    types
}

#[cfg(test)]
mod tests {
    #[test]
    fn scan_program_keeps_dependent_numeric_columns_paired() {
        let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON").map(std::path::PathBuf::from) else { return };
        let table = super::run_scan_program(Some(&python), "import numpy as np\na=np.array([1.,2.,3.])\nb=5-a\nscan_table={'a':a,'b':b}").unwrap().unwrap();
        match table {
            zlc_pulse::scan::ScanTable::Columns(columns) => assert_eq!(columns, vec![("a".into(), vec![1.,2.,3.]), ("b".into(),vec![4.,3.,2.])]),
            _ => panic!("expected named columns"),
        }
    }

    use super::*;
    use std::sync::mpsc::{Receiver, channel};
    use zlc_pulse::board::Fate;

    /// What the catalogue lets a command name, the editor does.
    #[test]
    fn every_edit_a_command_may_name_is_the_editors() {
        let mut editor = Editor::new(None, PathBuf::new());
        for (command, field) in [("pulse_edit", "edit"), ("pulse_scan", "op"), ("pulse_config", "op"), ("pulse_subpulse", "op")] {
            let names = zlc_bus::catalog::find(command).unwrap().tool()["inputSchema"]["properties"][field]["enum"].clone();
            for name in names.as_array().unwrap() {
                let answer = editor.command(command, json!({field: name}).as_object().unwrap(), false);
                assert!(!matches!(&answer, Err(why) if why.starts_with("unknown ")), "{command} {name}: {answer:?}");
            }
        }
    }

    /// A pulse host with the virtual board as the apparatus' sequencer, its lanes' events in a
    /// channel (nobody turns the window's loop unless a test does), and a pulse document of its own.
    fn host(name: &str) -> (PulseHost, Receiver<PulseEvent>, PathBuf) { host_of(name, Board::virtual_board(None).unwrap()) }

    fn host_of(name: &str, board: Arc<Board>) -> (PulseHost, Receiver<PulseEvent>, PathBuf) {
        let folder = std::env::temp_dir().join(format!("zlc_pulse_host_{}_{name}", std::process::id()));
        std::fs::create_dir_all(folder.join("pulses")).unwrap();
        let (sender, events) = channel();
        let sender = Mutex::new(sender);
        let post: Post = Arc::new(move |event| { let _ = sender.lock().unwrap().send(event); });
        let mut host = PulseHost::new(PulseDesk::new(post.clone()), post, SafeActions::new(), None, &folder.join("pulses"));
        host.device_opened("sequencer", "sequencer", Ok((board, None))).unwrap();
        let document = folder.join("pulses").join("shot.json");
        std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("../zlc-pulse/tests/pulses/imaging_template.json"), &document).unwrap();
        (host, events, document)
    }

    /// As the window states the workbench's runs: each named run (its node's instance is its own
    /// name here) claims the sequencer.
    fn claim(host: &PulseHost, runs: &[&str]) {
        host.desk.stated(Claims(runs.iter().map(|run| (run.to_string(), (run.to_string(), vec!["sequencer".to_owned()]))).collect()));
    }

    /// A run's board command, answered by the desk where it arrives: the window's loop does not turn.
    fn run_asks(host: &PulseHost, run: &str, action: &str, command: Value) -> Result<Value, String> {
        let (sender, answer) = channel();
        host.desk.ask(Who::Run { hosted: run.to_owned(), instance: run.to_owned() }, action, command, Box::new(move |result| { let _ = sender.send(result); }));
        answer.recv_timeout(Duration::from_secs(30)).expect("an answer")
    }

    /// A client's command, answered now or on a later turn of the window's loop (which this turns).
    fn ask(host: &mut PulseHost, events: &Receiver<PulseEvent>, action: &str, command: Value, claimant: Option<&str>) -> Result<Value, String> {
        match host.command(action, &command, false, 1, claimant.map(str::to_owned)) {
            Handled::Now(answer) => answer,
            Handled::Later => replies(host, events, 1).remove(0).1,
        }
    }

    /// The next `count` answers to requests, as the window's loop (which this turns) is given them.
    fn replies(host: &mut PulseHost, events: &Receiver<PulseEvent>, count: usize) -> Vec<(u64, Result<Value, String>)> {
        let mut told = Vec::new();
        while told.len() < count {
            match events.recv_timeout(Duration::from_secs(30)).expect("an answer") {
                PulseEvent::Reply { request, result } => told.push((request, result)),
                PulseEvent::Filed(filed) => host.filed(*filed),
                PulseEvent::PreviewSaved { request, result } => host.preview_saved(request, result),
                PulseEvent::Outcome(outcome) => host.deliver(outcome),
                PulseEvent::Touched => host.touched(),
                _ => {}
            }
        }
        told
    }

    /// A client's pulse command is answered by how it came out; the window's as soon as it is taken, to be shown as it goes.
    #[test]
    fn a_clients_pulse_command_is_answered_by_how_it_came_out() {
        let (mut host, events, document) = host("outcomes");
        ask(&mut host, &events, "pulse_open", json!({"path": document.display().to_string(), "discard_changes": true}), None).unwrap();
        let said = ask(&mut host, &events, "pulse_fire", json!({}), None).unwrap();
        assert_eq!((&said["until_stop"], last_fire(&host)), (&json!(true), Some((said["command_id"].as_u64().unwrap() as u32, Fate::Playing))));
        assert_eq!(ask(&mut host, &events, "pulse_stop", json!({}), None), Ok(json!({"stopped": true})));
        let synced = ask(&mut host, &events, "pulse_sync", json!({}), None).unwrap();
        assert!(synced["report"].as_str().is_some_and(|said| said.starts_with("Synced from the board")), "{synced}");
        assert_eq!(ask(&mut host, &events, "pulse_hold", json!({}), None), Err("There is no scan to hold a point of".into()));
        // A look tells the window's page nothing, and leaves what was last warned of.
        assert!(host.view().is_some() && host.view().is_none());
        assert_eq!(ask(&mut host, &events, "pulse_state", json!({}), None).unwrap()["last_warning"], "There is no scan to hold a point of");
        assert!(host.view().is_none());
        assert!(matches!(host.command("pulse_fire", &json!({}), true, 2, None), Handled::Now(Ok(said)) if said["accepted"] == true));
        // A document played by itself: what plays, without the pulse as it is archived.
        ask(&mut host, &events, "pulse_stop", json!({}), None).unwrap();
        let receipt = ask(&mut host, &events, "pulse_run", played(&document, 1), None).unwrap();
        assert_eq!(receipt.as_object().unwrap().keys().collect::<Vec<_>>(), ["command_id", "api_values", "timing"], "{receipt}");
        ask(&mut host, &events, "pulse_wait_done", json!({"command_id": receipt["command_id"], "timeout_seconds": 30}), None).unwrap();
        // The board does not take it.
        board(&host).close().unwrap();
        let refused = ask(&mut host, &events, "pulse_stop", json!({}), None).unwrap_err();
        assert!(refused.starts_with("Stop failed: "), "{refused}");
        let refused = ask(&mut host, &events, "pulse_fire", json!({}), None).unwrap_err();
        assert!(refused.starts_with("Firing stopped: "), "{refused}");
    }

    /// The open pulse's picture is a client's for the asking: drawn then, whichever page is shown, and of the pulse as it stands.
    #[test]
    fn the_open_pulse_is_drawn_for_whoever_asks_for_its_picture() {
        let (mut host, events, document) = host("picture");
        let drawn = |host: &mut PulseHost| {
            while host.drawing() {
                if let PulseEvent::Preview { result, key } = events.recv_timeout(Duration::from_secs(30)).expect("the drawing") { host.preview_drawn(result, key); }
            }
            host.picture().map(|(sequence, front)| (*sequence, front.width > 0)).map_err(|why| why.clone())
        };
        assert_eq!(drawn(&mut host), Ok((1, true)), "the new pulse it starts with");
        assert_eq!(drawn(&mut host), Ok((1, true)), "drawn once");
        host.editor.open_pulse(&document.display().to_string(), true).unwrap();
        assert_eq!((drawn(&mut host), host.editor.page()), (Ok((2, true)), "Edit"));
        // Its file is the answer of the command that saves it.
        let picture = document.with_file_name("picture.png");
        let saved = ask(&mut host, &events, "pulse_preview", json!({"save": true, "path": picture.display().to_string()}), None);
        assert_eq!((saved, picture.is_file()), (Ok(json!({"saved": [picture]})), true));
        // One that cannot be written: the page says so to either, and the operator alone is told in a dialog.
        for operator in [false, true] {
            assert!(matches!(host.command("pulse_preview", &json!({"save": true, "path": document.join("no folder.png").display().to_string()}), operator, 5, None), Handled::Later) != operator);
            let PulseEvent::PreviewSaved { request, result } = events.recv_timeout(Duration::from_secs(30)).expect("the saving") else { panic!("the saving") };
            host.preview_saved(request, result);
            let view = host.view().unwrap();
            let why = view["preview"]["status"].as_str().unwrap().to_owned();
            assert!(why.starts_with("Cannot save the preview: ") && view["preview"]["status_word"] == "error", "{why}");
            if operator { assert_eq!(view["message"]["text"], why); }
            else { assert_eq!((replies(&mut host, &events, 1), &view["message"]), (vec![(5, Err(why))], &Value::Null)); }
        }
        // One that has none as it stands says why, until it is drawn again.
        assert!(ask(&mut host, &events, "pulse_preview", json!({"size": "0x0"}), None).unwrap_err().contains("0x0"));
        ask(&mut host, &events, "pulse_edit", json!({"edit": "binding", "field_kind": "duration", "period_id": "load", "scan": false, "source": "config"}), None).unwrap();
        ask(&mut host, &events, "pulse_config", json!({"op": "binding", "field_id": "duration:load", "key": "wait"}), None).unwrap();
        board(&host).config().load_values(&[("wait".into(), (4.0, "V".into()))], "").unwrap();
        ask(&mut host, &events, "pulse_config", json!({"op": "mode", "enabled": true}), None).unwrap();
        let why = drawn(&mut host).unwrap_err();
        assert!(why.starts_with("Config error: "), "{why}");
        assert_eq!(ask(&mut host, &events, "pulse_preview", json!({"save": true}), None), Err(why));
        ask(&mut host, &events, "pulse_config", json!({"op": "mode", "enabled": false}), None).unwrap();
        assert_eq!(drawn(&mut host).map(|(_, drawn)| drawn), Ok(true));
    }

    fn played(document: &Path, repeats: u64) -> Value {
        json!({"document": document.display().to_string(), "run_repeats": repeats})
    }

    fn board(host: &PulseHost) -> Arc<Board> { host.editor.board().unwrap().clone() }

    /// The board's last FIRE, by the command id it was answered with, and what became of it.
    fn last_fire(host: &PulseHost) -> Option<(u32, Fate)> { board(host).last_fire().map(|last| (last.command_id.expect("answered"), last.fate)) }

    /// A diagnostics archive carries the pulse documents the board played this session, as files, and
    /// the pulse it holds now, as it holds it.
    #[test]
    fn the_pulses_played_and_held_are_named_for_a_diagnostics_archive() {
        let (host, _events, document) = host("diagnostics");
        claim(&host, &["scan#1"]);
        let held = |documents: &[NamedDocument]| documents.iter().find_map(|named| match &named.source {
            DocumentSource::Held { name, bytes } if name == "board-held-pulse.json" => Some(bytes.clone()), _ => None });
        let before = host.desk.diagnostic_documents();
        assert!(before.iter().all(|named| named.why != "played on the board") && held(&before).is_none(), "nothing played, nothing held");
        run_asks(&host, "scan#1", "pulse_run", played(&document, 1)).unwrap();
        let documents = host.desk.diagnostic_documents();
        let files: Vec<(&str, &str, &Path)> = documents.iter().filter_map(|named| match &named.source {
            DocumentSource::File(path) => Some((named.why.as_str(), named.contract.as_str(), path.as_path())), _ => None }).collect();
        assert_eq!(files.len(), 1, "{files:?}");
        assert_eq!((files[0].0, files[0].1, files[0].2.file_name()), ("played on the board", PULSE_CONTRACT, document.file_name()));
        let held: Value = serde_json::from_slice(&held(&documents).expect("the board holds what it played")).unwrap();
        assert!(held.is_object(), "a pulse document: {held}");
    }

    /// A run's play, its report wait and its Stop are answered off the window's turn: nothing here
    /// turns the loop, and what the board did reaches the window as one coalesced notice.
    #[test]
    fn a_runs_board_commands_are_answered_while_the_window_does_not_turn() {
        let (host, events, document) = host("offloop");
        claim(&host, &["scan#1"]);
        let id = run_asks(&host, "scan#1", "pulse_run", played(&document, 1)).unwrap()["command_id"].as_u64().unwrap();
        run_asks(&host, "scan#1", "pulse_wait_done", json!({"command_id": id, "timeout_seconds": 30})).unwrap();
        let id = run_asks(&host, "scan#1", "pulse_run", played(&document, 0)).unwrap()["command_id"].as_u64().unwrap() as u32;
        assert!(run_asks(&host, "scan#1", "pulse_stop", json!({})).unwrap()["status"].is_u64());
        assert_eq!(last_fire(&host), Some((id, Fate::Safed)));
        let notices: Vec<PulseEvent> = events.try_iter().collect();
        assert_eq!(notices.iter().filter(|event| matches!(event, PulseEvent::Touched)).count(), 1, "one notice until the window takes it");
        assert!(!notices.iter().any(|event| matches!(event, PulseEvent::Reply { .. })), "a run's answer never passes the window");
    }

    /// A run that asks before the window stated it (its start reply still on the way) is answered
    /// at the window's next statement: held to the claims then, refused when it holds none.
    #[test]
    fn a_run_asking_before_its_claims_are_stated_is_judged_at_the_next_statement() {
        let (host, _events, document) = host("parked");
        claim(&host, &[]);
        let (sender, answer) = channel();
        for run in ["early#1", "stranger#1"] {
            let sender = sender.clone();
            host.desk.ask(Who::Run { hosted: run.to_owned(), instance: run.to_owned() }, "pulse_run", played(&document, 1),
                          Box::new(move |result| { let _ = sender.send((run, result)); }));
        }
        assert!(answer.recv_timeout(Duration::from_millis(200)).is_err(), "held until the window states its runs");
        claim(&host, &["early#1"]);
        let mut answers: Vec<(&str, Result<Value, String>)> = (0..2).map(|_| answer.recv_timeout(Duration::from_secs(30)).unwrap()).collect();
        answers.sort_by_key(|(run, _)| *run);
        assert!(answers[0].1.as_ref().unwrap()["command_id"].is_u64(), "{:?}", answers[0]);
        assert!(answers[1].1.as_ref().unwrap_err().contains("does not claim"), "{:?}", answers[1]);
        let id = answers[0].1.as_ref().unwrap()["command_id"].as_u64().unwrap();
        run_asks(&host, "early#1", "pulse_wait_done", json!({"command_id": id, "timeout_seconds": 30})).unwrap();
    }

    /// One play of `document` by `run` that reports: the digest of the program the board played.
    fn played_digest(host: &PulseHost, run: &str, document: &Path) -> String {
        let receipt = run_asks(host, run, "pulse_run", played(document, 1)).unwrap();
        run_asks(host, run, "pulse_wait_done", json!({"command_id": receipt["command_id"], "timeout_seconds": 30})).unwrap();
        receipt["timing"]["digest"].as_str().unwrap().to_owned()
    }

    /// `file`, its JSON changed by `change`.
    fn rewrite(file: &Path, change: impl FnOnce(&mut Value)) {
        let mut tree: Value = serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        change(&mut tree);
        std::fs::write(file, tree.to_string()).unwrap();
    }

    /// A run whose pulse `changed` (its document or a Subpulse file it resolves) between two plays
    /// keeps playing the pulse it began with and says so once; a new run plays the changed file.
    fn a_run_keeps_its_pulse(host: &PulseHost, events: &Receiver<PulseEvent>, document: &Path, changed: impl FnOnce()) {
        claim(host, &["scan#1", "scan#2"]);
        let began = played_digest(host, "scan#1", document);
        let kept = || events.try_iter().filter(|event| matches!(event, PulseEvent::Log { line, .. } if line.contains("ZLC PULSE KEPT for scan#1"))).count();
        assert_eq!(kept(), 0, "nothing changed yet");
        changed();
        for _ in 0..2 { assert_eq!(played_digest(host, "scan#1", document), began, "the run plays the pulse it began with"); }
        assert_eq!(kept(), 1, "the change is said once for the run");
        assert_ne!(played_digest(host, "scan#2", document), began, "a new run plays the changed file");
        assert_eq!(kept(), 0, "the new run began with the changed file: nothing to say");
    }

    #[test]
    fn a_run_plays_the_pulse_it_began_with() {
        let (host, events, document) = host("pinned");
        a_run_keeps_its_pulse(&host, &events, &document, || rewrite(&document, |tree| tree["periods"][1]["duration"] = json!(0.03)));
    }

    /// `document` with its second period in a Subpulse file, which this is.
    fn with_subpulse(document: &Path) -> PathBuf {
        let (sequence, _) = zlc_pulse::codec::read_pulse_document(document).unwrap();
        let period = sequence.periods[1].period_id.clone();
        let grouped = zlc_pulse::components::group_component(&sequence, &[period], "part", Some("part"), &[]).unwrap();
        let subpulse = document.with_file_name("part.json");
        std::fs::write(&subpulse, zlc_pulse::codec::subpulse_to_tree(&zlc_pulse::components::extract_subpulse(&grouped, "part").unwrap()).readable()).unwrap();
        let sourced = zlc_pulse::components::set_subpulse_source(&grouped, "part", "config", Some("part.json")).unwrap()
            .with(|parts| parts.config_enabled = true).unwrap();
        std::fs::write(document, zlc_pulse::codec::sequence_to_tree(&sourced).readable()).unwrap();
        subpulse
    }

    /// The pulse a run began with includes its Subpulse files as they were then.
    #[test]
    fn a_run_plays_the_subpulses_it_began_with() {
        let (host, events, document) = host("pinned_subpulse");
        let subpulse = with_subpulse(&document);
        a_run_keeps_its_pulse(&host, &events, &document, || rewrite(&subpulse, |tree| tree["periods"][0]["duration"] = json!(0.03)));
    }

    /// v2 device use: while a run holds the board, no other client plays on it or stops it. What became of a FIRE is
    /// anybody's to ask: it takes nothing from the run.
    #[test]
    fn only_the_holding_run_drives_the_board() {
        let (mut host, events, document) = host("claimed");
        claim(&host, &["Calibration"]);
        let claimant = Some("Calibration");
        let id = run_asks(&host, "Calibration", "pulse_run", played(&document, 1)).unwrap()["command_id"].clone();
        for (action, command) in [("pulse_run", json!({"document": document.display().to_string()})), ("pulse_stop", json!({}))] {
            assert_eq!(ask(&mut host, &events, action, command, claimant).unwrap_err(), "device is in use by Calibration", "{action}");
        }
        let wait = |seconds: f64| json!({"command_id": id, "timeout_seconds": seconds});
        assert_eq!(ask(&mut host, &events, "pulse_wait_done", wait(0.0), claimant), Ok(json!({"timed_out": true})));
        let seen = ask(&mut host, &events, "pulse_wait_done", wait(30.0), claimant).unwrap();
        assert_eq!((&seen["command_id"], run_asks(&host, "Calibration", "pulse_wait_done", wait(30.0))), (&id, Ok(seen.clone())));
    }

    /// A client plays a pulse and does not come back for its report: once it has ended the window knows, and the next one plays.
    #[test]
    fn a_pulse_nobody_waits_for_is_over_when_it_has_ended() {
        let (mut host, events, document) = host("untaken");
        let running = |host: &PulseHost| host.facts()["running"].as_bool().unwrap();
        for _ in 0..2 {
            ask(&mut host, &events, "pulse_run", played(&document, 1), None).unwrap();
            assert!(running(&host), "whoever reads the state after the answer finds it so");
            while running(&host) {
                match events.recv_timeout(Duration::from_secs(30)).expect("the board's change") {
                    PulseEvent::Outcome(outcome) => host.deliver(outcome),
                    PulseEvent::Touched => host.touched(),
                    _ => {}
                }
            }
        }
    }

    /// A Stop ends all that was asked for before it, begun or not: a play that still waited for the board's lane then does
    /// not begin after it, whoever asked for it and whichever Stop that was. One asked for after it plays.
    #[test]
    fn nothing_asked_for_before_a_stop_plays_after_it() {
        for (stop, play) in [("pulse_stop", "pulse_run"), ("stop_all", "pulse_run"), ("pulse_stop", "pulse_fire"), ("stop_all", "pulse_fire")] {
            let (mut host, events, document) = host(&format!("{stop}_{play}"));
            ask(&mut host, &events, "pulse_open", json!({"path": document.display().to_string(), "discard_changes": true}), None).unwrap();
            let asked = if play == "pulse_run" { played(&document, 0) } else { json!({}) };
            let (free, held) = channel::<()>();
            host.desk.device_lane().run(move || { let _ = held.recv(); });
            assert!(matches!(host.command(play, &asked, false, 2, None), Handled::Later));
            let mut answers = BTreeMap::new();
            let mut hear = |host: &mut PulseHost, request: u64| while !answers.contains_key(&request) {
                match events.recv_timeout(Duration::from_secs(30)).expect("an answer") {
                    PulseEvent::Reply { request, result } => { answers.insert(request, result); }
                    PulseEvent::Outcome(outcome) => host.deliver(outcome),
                    PulseEvent::Touched => host.touched(),
                    _ => {}
                }
            };
            // The Stop is answered while the play still waits.
            if stop == "stop_all" { assert_eq!(host.safe_actions.make_safe(), Vec::<String>::new()); }
            else {
                assert!(matches!(host.command(stop, &json!({}), false, 3, None), Handled::Later));
                hear(&mut host, 3);
            }
            drop(free);
            hear(&mut host, 2);
            assert_eq!(board(&host).last_fire(), None, "{stop} after {play}: {answers:?}");
            assert!(answers[&2].as_ref().unwrap_err().ends_with(zlc_pulse::board::STOPPED), "{stop} after {play}: {answers:?}");
            assert!(ask(&mut host, &events, play, asked, None).unwrap()["command_id"].is_u64(), "asked for after it, it plays");
            assert_eq!(last_fire(&host).map(|(_, fate)| fate), Some(Fate::Playing));
            board(&host).safe().unwrap();
        }
    }

    /// Closing the sequencer is its Stop: at once, whatever the board's lane is at, and nothing that waited there plays.
    #[test]
    fn nothing_plays_on_a_sequencer_that_is_being_closed() {
        let (mut host, events, document) = host("closing");
        let board = board(&host);
        let first = ask(&mut host, &events, "pulse_run", played(&document, 0), None).unwrap()["command_id"].as_u64().unwrap() as u32;
        let (free, held) = channel::<()>();
        host.desk.device_lane().run(move || { let _ = held.recv(); });
        assert!(matches!(host.command("pulse_run", &played(&document, 0), false, 2, None), Handled::Later));
        host.close_device("sequencer");
        assert!(board.wait_report(first, Some(Duration::from_secs(10))).unwrap_err().message.contains("the board was made safe"), "while its lane is at something else");
        drop(free);
        let (_, answer) = replies(&mut host, &events, 1).remove(0);
        assert!(answer.unwrap_err().ends_with(zlc_pulse::board::LET_GO));
        assert_eq!(board.last_fire().map(|last| (last.command_id, last.fate)), Some((Some(first), Fate::Safed)), "nothing more was fired");
        host.shutdown();
    }

    /// A run that ends with its FIRE unreported -- its process died, say -- leaves the board SAFE.
    #[test]
    fn a_run_ended_without_its_stop_leaves_the_board_safe() {
        let (host, events, document) = host("ended");
        claim(&host, &["scan#1"]);
        let id = run_asks(&host, "scan#1", "pulse_run", played(&document, 0)).unwrap()["command_id"].as_u64().unwrap() as u32;
        assert_eq!(last_fire(&host), Some((id, Fate::Playing)), "still running");
        let finished = HostEvent::RunFinished { instance: "scan#1".into(), run: "scan#1".into(), outcome: "failed".into(), result: Value::Null,
                                                error: None, generation: None };
        assert!(host.desk.hears(finished).is_some(), "the window still hears a run's end");
        loop {
            if let PulseEvent::Log { line, .. } = events.recv_timeout(Duration::from_secs(30)).expect("the SAFE") { assert!(line.contains("ZLC SAFE after scan#1"), "{line}"); break; }
        }
        assert_eq!(last_fire(&host), Some((id, Fate::Safed)));
    }

    type Reply<T> = zlc_pulse::Result<T>;

    /// A board in memory that carries out a FIRE and no SAFE while its answers to both are `lost`.
    struct Line { board: zlc_pulse::transport::MemoryRegisterTransport, lost: std::sync::atomic::AtomicBool }

    impl zlc_pulse::transport::RegisterTransport for Line {
        fn start(&self) -> Reply<()> { self.board.start() }
        fn close(&self) -> Reply<()> { self.board.close() }
        fn write_words(&self, rows: &[(u32, u32)], stop: Option<&Event>, deadline: Option<std::time::Instant>) -> Reply<()> { self.board.write_words(rows, stop, deadline) }
        fn read_words(&self, offset: u32, count: u32, stop: Option<&Event>, deadline: Option<std::time::Instant>) -> Reply<Vec<u32>> { self.board.read_words(offset, count, stop, deadline) }
        fn command(&self, code: u32, id: u32, runs: u32, scans: u32, stop: Option<&Event>, deadline: Option<std::time::Instant>) -> Reply<(u32, u32)> {
            let lost = self.lost.load(Ordering::SeqCst) && [zlc_pulse::wire::CMD_FIRE, zlc_pulse::wire::CMD_SAFE].contains(&code);
            let answer = if lost && code == zlc_pulse::wire::CMD_SAFE { Ok((0, 0)) } else { self.board.command(code, id, runs, scans, stop, deadline) };
            if lost { Err(zlc_pulse::Error::new(zlc_pulse::Kind::Timeout, "no answer")) } else { answer }
        }
    }

    /// [`host_of`] a pulse server whose board is a [`Line`].
    fn lined(name: &str) -> (Arc<Line>, zlc_pulse::remote::PulseRemoteServer, PulseHost, Receiver<PulseEvent>, PathBuf) {
        let config = zlc_pulse::wire::require_streamer_config(&zlc_pulse::wire::load_streamer_config(None).unwrap().source.unwrap()).unwrap();
        let target = zlc_pulse::manifest::target_from_config(&config, None, None).unwrap();
        let line = Arc::new(Line { board: zlc_pulse::transport::MemoryRegisterTransport::new(&config.params, false, false).unwrap(), lost: false.into() });
        let streamer = zlc_pulse::device::PulseStreamer::new(line.clone(), config.params, config.clock_hz, target).unwrap();
        streamer.open().unwrap();
        let mut server = zlc_pulse::remote::PulseRemoteServer::bind("127.0.0.1:0", streamer, false).unwrap();
        server.start().unwrap();
        let (host, events, document) = host_of(name, Board::remote("127.0.0.1", server.address().port()).unwrap());
        (line, server, host, events, document)
    }

    /// A FIRE the board has not answered is the run's as any other: what may play of it when the run ends is made SAFE.
    #[test]
    fn a_run_ended_with_an_unanswered_fire_leaves_the_board_safe() {
        let (line, mut server, host, events, document) = lined("unanswered");
        claim(&host, &["scan#1"]);
        let staged = |stage: &str| { let mut run = played(&document, 0); run["stage"] = json!(stage); run_asks(&host, "scan#1", "pulse_run", run) };
        staged("load").unwrap();
        line.lost.store(true, Ordering::SeqCst);
        let failed = staged("fire").unwrap_err();
        assert!(failed.contains("no answer"), "{failed}");
        assert_eq!((board(&host).playing(), line.board.status()), (Some(true), zlc_pulse::wire::STATUS_RUNNING));
        line.lost.store(false, Ordering::SeqCst);
        host.desk.hears(HostEvent::RunFinished { instance: "scan#1".into(), run: "scan#1".into(), outcome: "failed".into(), result: Value::Null, error: None, generation: None });
        loop {
            if let PulseEvent::Log { line, .. } = events.recv_timeout(Duration::from_secs(30)).expect("the SAFE") { assert!(line.contains("ZLC SAFE after scan#1"), "{line}"); break; }
        }
        assert_eq!((board(&host).playing(), line.board.status()), (Some(false), 0));
        let mut host = host;
        host.shutdown();
        server.close();
    }

    /// A board let go while it plays, that is not known to be safe, is said to play on: by its close, which keeps the
    /// device, where it answers that it did not go safe; in the device's log where its server is gone, or its computer is
    /// (`lose_device`), and it is let go all the same.
    #[test]
    fn a_board_let_go_that_may_still_play_is_said_to() {
        for how in ["not safe", "server gone", "lost", "world lost"] {
            let (line, mut server, mut host, events, document) = lined(&format!("let_go_{}", how.replace(' ', "_")));
            claim(&host, &["scan#1"]);
            let id = run_asks(&host, "scan#1", "pulse_run", played(&document, 0)).unwrap()["command_id"].as_u64().unwrap();
            if how == "server gone" { server.close(); } else { line.lost.store(true, Ordering::SeqCst); }
            if how == "world lost" { host.given.as_mut().unwrap().world = Some(world_instance("sequencer")); }
            if how.ends_with("lost") {
                let mut lost = if how == "lost" { "sequencer".to_owned() } else { world_instance("sequencer") };
                host.lose_device(&mut lost);
                assert!(lost == "sequencer" && host.given.is_none(), "{how}: {lost}");
            } else { host.close_device("sequencer"); }
            let said = loop {
                match events.recv_timeout(Duration::from_secs(30)).expect("what is left there") {
                    PulseEvent::Log { line, .. } if line.contains("ZLC CLOSED: ") => break line,
                    PulseEvent::Closed { error, .. } => break error.expect("not safe"),
                    _ => {}
                }
            };
            assert_eq!(said.contains("ZLC CLOSED: "), how != "not safe", "{how}: {said}");
            assert!(said.contains(&format!("FIRE {id} could not be followed to its end and may still play: ")), "{how}: {said}");
            if how == "server gone" {
                assert!(matches!(events.recv_timeout(Duration::from_secs(30)), Ok(PulseEvent::Closed { error: None, .. })), "let go all the same");
            }
            line.lost.store(false, Ordering::SeqCst);
            host.shutdown();
            server.close();
        }
    }

    /// Closing the window does not wait for the board: its SAFE close runs on the SAFE lane, however
    /// slow, and is told when done; the application's end waits for it, so the board is SAFE first.
    #[test]
    fn the_windows_close_makes_the_board_safe_off_the_turn_and_its_end_waits_for_it() {
        struct SlowSafe(Mutex<Option<std::time::Instant>>);
        impl World for SlowSafe {
            fn play_run(&self, _timeline: &Json, _begins: u64, _stop: &Arc<Event>) -> zlc_pulse::Result<()> { Ok(()) }
            fn safe(&self) { std::thread::sleep(Duration::from_millis(600)); *lock(&self.0) = Some(std::time::Instant::now()); }
        }
        for awaited in [false, true] {
            let (mut host, events, _document) = host(if awaited { "shutdown_awaited" } else { "shutdown" });
            let world = Arc::new(SlowSafe(Mutex::new(None)));
            board(&host).set_world(Some(world.clone()));
            let began = std::time::Instant::now();
            host.shutdown();
            host.shutdown();
            assert!(began.elapsed() < Duration::from_millis(300), "the turn goes on: {:?}", began.elapsed());
            assert!(!host.shut_down() && lock(&world.0).is_none(), "the board is still closing");
            if awaited {
                // The application ends while it closes: its end waits for the SAFE.
                host.await_shutdown();
            } else {
                loop { if matches!(events.recv_timeout(Duration::from_secs(30)).expect("the close is told"), PulseEvent::ShutDown) && host.shut_down() { break; } }
            }
            assert!(host.shut_down());
            let safed = lock(&world.0).expect("SAFE at the window's close");
            assert!(safed - began >= Duration::from_millis(600));
        }
    }

    /// The local board's UART is found on Init (it binds that port): a JTAG or memory board has
    /// nothing to find, and its server never probes -- `auto` with none found is the JTAG cable,
    /// `uart` without a port is refused, and a named port is the only one it opens.
    #[test]
    fn the_local_board_is_found_on_init_and_its_server_never_probes() {
        let local = device_descriptors().into_iter().find(|item| item["type_id"] == "sequencer.local").unwrap();
        assert_eq!((&local["resources"], &local["queries"]), (&json!(["serial:{uart_port}"]), &json!(["resolve"])));
        for backend in ["jtag-axi", "memory"] {
            let answer = resolve("sequencer.local", &json!({"backend": backend, "uart_port": ""}), &["serial:COM3".to_owned()], Duration::from_secs(1));
            assert_eq!(answer.unwrap(), json!({"found": {}, "note": ""}), "{backend}");
        }
        let line = |parameters: Value| server_arguments(&parameters).map(|(backend, arguments)| (backend.to_owned(), arguments.join(" ")));
        let (backend, arguments) = line(json!({"backend": "auto", "uart_port": " ", "port": 18861})).unwrap();
        assert!(backend == "jtag-axi" && arguments.ends_with("--backend jtag-axi --port 18861"), "{arguments}");
        let (backend, arguments) = line(json!({"backend": "auto", "uart_port": "COM5", "port": 18861})).unwrap();
        assert!(backend == "auto" && arguments.ends_with("--backend auto --port 18861 --uart-port COM5"), "{arguments}");
        assert_eq!(line(json!({"backend": "uart", "uart_port": ""})).unwrap_err(), "no UART port: Init finds it, or set one");
        assert!(line(json!({"backend": "uart", "uart_port": "COM5"})).unwrap().1.ends_with("--backend uart --port 0 --uart-port COM5"));
    }

    /// The transport the server took is the board's `device_info`, and a row on Auto that came up
    /// over JTAG says so on the Init line -- from the server's ready line, whichever way it got there.
    #[test]
    fn the_transport_taken_is_said_and_jtag_under_auto_is_noted() {
        let uart = json!({"type": "pulse-server", "port": 1, "transport": "uart", "uart_port": "COM5", "attempts": ["COM5: word63 fingerprint matched"]});
        assert_eq!((transport_taken(&uart), transport_note("auto", &uart)), ("UART COM5".to_owned(), None));
        let probed = json!({"transport": "jtag-axi", "attempts": ["COM10: opened, no matching board: UART reply timed out"]});
        assert_eq!((transport_taken(&probed), probe_attempts(&probed)), ("JTAG-to-AXI (Vivado)".to_owned(), vec!["COM10: opened, no matching board: UART reply timed out"]));
        assert_eq!(transport_note("auto", &probed).unwrap(),
                   "opened over JTAG-to-AXI under Auto, not its UART: no board UART answered (COM10: opened, no matching board: UART reply timed out)");
        // Init found no UART first (its resolve said what it tried): the server was sent to JTAG and probed nothing.
        let sent = json!({"transport": "jtag-axi", "attempts": [], "reason": "explicit jtag-axi backend"});
        assert_eq!(transport_note("auto", &sent).unwrap(), "opened over JTAG-to-AXI under Auto, not its UART");
        assert_eq!(transport_note("jtag-axi", &sent), None, "chosen, not fallen back to");
    }

    /// Whatever the local pulse server says besides its records is a line of the device's log, in its words.
    #[test]
    fn every_other_line_of_a_server_is_in_its_devices_log() {
        let logged = |line: &str| match server_said(line, &Value::Null) { Said::Narration(line) => line[11..].to_owned(), Said::Owner(_) => panic!("{line}") };
        assert_eq!(logged("[1766812345.250] ZLC ACCEPTED client=127.0.0.1:50000 owner"), "ZLC ACCEPTED client=127.0.0.1:50000 owner");
        assert_eq!(logged("[Vivado 12-1] a line of another program"), "[Vivado 12-1] a line of another program");
    }

    /// The local pulse server says who owns its board; while another client holds it this
    /// application's client sends nothing -- a run's play and Stop are refused with who holds it, the
    /// archive says it, the device log and `held_by` fact name it -- and once that client lets it go
    /// nothing here takes it back unasked; taken back, it is this application's again.
    #[test]
    fn a_board_held_by_another_client_of_its_server_is_said_and_never_taken_unasked() {
        use zlc_pulse::remote::{PulseRemoteServer, RemotePulseStreamer};
        // The board's own server, on the memory twin of the deployed board, telling its owner as its stdout line does.
        let found = zlc_pulse::wire::load_streamer_config(None).unwrap();
        let config = zlc_pulse::wire::require_streamer_config(found.source.as_ref().unwrap()).unwrap();
        let target = zlc_pulse::manifest::target_from_config(&config, None, None).unwrap();
        let memory = Arc::new(zlc_pulse::transport::MemoryRegisterTransport::new(&config.params, false, false).unwrap());
        let streamer = zlc_pulse::device::PulseStreamer::new(memory, config.params, config.clock_hz, target).unwrap();
        streamer.open().unwrap();
        let mut server = PulseRemoteServer::bind("127.0.0.1:0", streamer, false).unwrap();
        let (told, owners) = channel::<String>();
        let told = Mutex::new(told);
        server.on_owner(move |owner| { let _ = lock(&told).send(Json::object(vec![("type", Json::str("pulse-owner")), ("owner", Json::opt_str(owner))]).compact_text()); });
        server.start().unwrap();
        let port = server.address().port();
        let folder = std::env::temp_dir().join(format!("zlc_pulse_host_{}_held", std::process::id()));
        std::fs::create_dir_all(folder.join("pulses")).unwrap();
        let (sender, events) = channel();
        let sender = Mutex::new(sender);
        let post: Post = Arc::new(move |event| { let _ = sender.lock().unwrap().send(event); });
        let mut host = PulseHost::new(PulseDesk::new(post.clone()), post, SafeActions::new(), None, &folder.join("pulses"));
        host.device_opened("sequencer", "sequencer", Ok((Board::remote("127.0.0.1", port).unwrap(), None))).unwrap();
        let document = folder.join("pulses").join("shot.json");
        std::fs::copy(Path::new(env!("CARGO_MANIFEST_DIR")).join("../zlc-pulse/tests/pulses/imaging_template.json"), &document).unwrap();
        // Each owner line as the stdout reader hears it, applied on the window's turn.
        let hear = |host: &mut PulseHost| {
            let line = owners.recv_timeout(Duration::from_secs(10)).expect("an owner line");
            let Said::Owner(owner) = server_said(&line, &serde_json::from_str(&line).unwrap()) else { panic!("{line} is an owner line") };
            host.owner_changed("sequencer", owner.clone());
            owner
        };
        let logged = |events: &Receiver<PulseEvent>, start: &str| loop {
            if let PulseEvent::Log { line, .. } = events.recv_timeout(Duration::from_secs(10)).expect("a log line") { if line.contains(start) { return line; } }
        };
        // The device's `held_by` fact as it now states it (said to the workbench only when it changed).
        let held_by = |host: &mut PulseHost| { host.device_facts(); host.facts["held_by"].clone() };
        assert_eq!(hear(&mut host).and_then(|owner| owner.parse().ok()), board(&host).client_address(), "its own client owns it");
        assert_eq!(held_by(&mut host), Value::Null);
        claim(&host, &["scan#1"]);
        let id = run_asks(&host, "scan#1", "pulse_run", played(&document, 0)).unwrap()["command_id"].as_u64().unwrap() as u32;
        // Another program on this computer takes the board over: nobody while its takeover SAFE runs, then it.
        let other = RemotePulseStreamer::new("127.0.0.1", port, None, Duration::from_secs(2)).unwrap();
        other.open().unwrap();
        let holder = format!("another program on this computer ({})", other.local_address().unwrap());
        assert_eq!(hear(&mut host), None);
        assert_eq!(hear(&mut host), Some(other.local_address().unwrap().to_string()));
        let line = logged(&events, "ZLC HELD BY");
        assert!(line.ends_with(&format!("ZLC HELD BY {holder}: this application's commands to the board are refused until it is this application's again")), "{line}");
        let refusal = format!("the pulse board is held by {holder}: its pulse server gave that client the board, so this application sends it nothing -- \
                               open the device again to take it back here");
        assert_eq!(last_fire(&host), Some((id, Fate::Safed)), "the takeover SAFEd what this application played");
        let refused = run_asks(&host, "scan#1", "pulse_run", played(&document, 1)).unwrap_err();
        assert!(refused.contains(&refusal) && !refused.contains("not open"), "not a connection error: {refused}");
        assert_eq!(run_asks(&host, "scan#1", "pulse_stop", json!({})).unwrap_err(), format!("the board did not go SAFE: {refusal}"));
        assert!(other.snapshot().is_ok(), "nothing here took it back");
        let documents = host.desk.diagnostic_documents();
        let named: Vec<(&str, Option<&[u8]>)> = documents.iter().map(|named| match &named.source {
            DocumentSource::Held { name, bytes } => (name.as_str(), Some(bytes.as_slice())), DocumentSource::File(_) => ("file", None) }).collect();
        assert!(named.contains(&("board-holder.txt", Some(refusal.as_bytes()))) && !named.iter().any(|(name, _)| name.starts_with("board-held-pulse")), "{named:?}");
        assert_eq!(held_by(&mut host), json!(holder));
        // It lets the board go: SAFE and held by nobody, and this application does not take it unasked.
        other.disconnect();
        assert_eq!(hear(&mut host), None);
        assert!(logged(&events, "ZLC HELD BY NOBODY").contains(&format!("{holder} let the board go")));
        assert_eq!(held_by(&mut host), json!(format!("nobody ({holder} let it go)")));
        assert!(run_asks(&host, "scan#1", "pulse_run", played(&document, 1)).unwrap_err().starts_with("the pulse board is held by nobody: "));
        // Taken back (what Remote off does): its own again.
        board(&host).rejoin().unwrap();
        assert_eq!(hear(&mut host).and_then(|owner| owner.parse().ok()), board(&host).client_address());
        logged(&events, "ZLC HELD HERE");
        assert_eq!(held_by(&mut host), Value::Null);
        let id = run_asks(&host, "scan#1", "pulse_run", played(&document, 0)).unwrap()["command_id"].as_u64().unwrap();
        assert!(id > 0);
        run_asks(&host, "scan#1", "pulse_stop", json!({})).unwrap();
        host.shutdown();
        host.await_shutdown();
        server.close();
    }

    /// v2 slm_rearrangement: the Pulse is loaded first and the FIRE is then the FIRE alone.
    #[test]
    fn a_run_loads_then_fires() {
        let (host, _events, document) = host("stages");
        claim(&host, &["rearrangement#1"]);
        let mut load = played(&document, 1);
        load["stage"] = json!("load");
        let loaded = run_asks(&host, "rearrangement#1", "pulse_run", load).unwrap();
        assert!(loaded.get("command_id").is_none() && loaded["timing"]["periods"].is_array(), "{loaded}");
        assert_eq!(board(&host).last_fire(), None, "loaded, not fired");
        let mut fire = played(&document, 1);
        fire["stage"] = json!("fire");
        let fired = run_asks(&host, "rearrangement#1", "pulse_run", fire).unwrap();
        let id = fired["command_id"].as_u64().unwrap();
        run_asks(&host, "rearrangement#1", "pulse_wait_done", json!({"command_id": id, "timeout_seconds": 30})).unwrap();
    }

    #[test]
    fn split_scan_receipt_preserves_loaded_columns_and_api_values() {
        let (host, _events, document) = host("scan_receipt");
        claim(&host, &["scan#1"]);
        let mut load=played(&document,1);
        load["stage"]=json!("load");
        load["api_values"]=json!({"duration:short":[0.000100003,"s"]});
        load["scan"]=json!({"fields":["duration:long_after","duration:long_before"],
            "rows":[[0.000400003,0.000200007],[0.000500003,0.000300007]]});
        let loaded=run_asks(&host,"scan#1","pulse_run",load).unwrap();
        let mut fire=played(&document,1);fire["stage"]=json!("fire");
        let fired=run_asks(&host,"scan#1","pulse_run",fire.clone()).unwrap();
        run_asks(&host,"scan#1","pulse_wait_done",json!({"command_id":fired["command_id"],"timeout_seconds":30})).unwrap();
        assert_eq!(fired["scan"],loaded["scan"],"FIRE must retain LOAD's named, quantized table");
        assert_eq!(fired["api_values"],loaded["api_values"],"calibration consumes these too");
        assert!(fired["scan"]["rows"].is_array());
        assert_ne!(fired["scan"]["rows"][0][0],json!(0.000400003),"test must exercise hardware quantization");
        if let Some(path)=std::env::var_os("ZLC_SCAN_RECEIPT_FIXTURE") {
            // As a run that watches it is told.
            let done=to_value(&done_json(board(&host).wait_report(fired["command_id"].as_u64().unwrap() as u32,None).unwrap().as_ref()));
            std::fs::write(path,json!({"loaded":loaded,"fired":fired,"done":done}).to_string()).unwrap();
        }
        // Replacing only the table also invalidates the staged load.
        let board=board(&host);let held=board.applied().unwrap().unwrap();
        let mut rows=(*held.rows).clone();rows.reverse();
        board.load(&board.leave(),held.program.clone(),held.source.clone(),rows).unwrap();
        let refused=run_asks(&host,"scan#1","pulse_run",fire).unwrap_err();
        assert!(refused.contains("loaded"),"{refused}");
        let mut load=played(&document,1);load["stage"]=json!("load");
        load["api_values"]=json!({"duration:short":[0.0002,"s"]});
        let loaded=run_asks(&host,"scan#1","pulse_run",load).unwrap();
        let mut fire=played(&document,1);fire["stage"]=json!("fire");
        let again=run_asks(&host,"scan#1","pulse_run",fire.clone()).unwrap();
        assert!(again.get("scan").is_none(),"an API-only LOAD must not retain an earlier scan table");
        assert_eq!(again["api_values"],loaded["api_values"]);
        run_asks(&host,"scan#1","pulse_wait_done",json!({"command_id":again["command_id"],"timeout_seconds":30})).unwrap();
        let direct=run_asks(&host,"scan#1","pulse_run",played(&document,1)).unwrap();
        run_asks(&host,"scan#1","pulse_wait_done",json!({"command_id":direct["command_id"],"timeout_seconds":30})).unwrap();
        assert!(run_asks(&host,"scan#1","pulse_run",fire).unwrap_err().contains("load it first"),"a combined run supersedes any staged LOAD");
    }

    /// The Pulse Editor's open and save read and write their file off the window's turn: the
    /// command waits for its file, and its answer for the file it wrote.
    #[test]
    fn open_and_save_read_and_write_their_files_off_the_window() {
        let (mut host, events, document) = host("files");
        let path = document.display().to_string();
        assert!(matches!(host.command("pulse_open", &json!({"path": path, "discard_changes": true}), false, 7, None), Handled::Later), "the file is read first");
        assert_eq!(replies(&mut host, &events, 1), [(7, Ok(json!({"path": path})))]);
        let copy = document.with_file_name("copy.json");
        host.command("pulse_edit", &json!({"edit": "run_repeats", "repeats": 3}), false, 8, None);
        assert!(matches!(host.command("pulse_save", &json!({"path": copy.display().to_string()}), false, 9, None), Handled::Later), "written first");
        assert!(host.view().is_some_and(|view| view["dirty"] == true && view["path"] == path.as_str()), "saved once it is written");
        assert_eq!(replies(&mut host, &events, 1), [(9, Ok(json!({"path": copy.display().to_string()})))]);
        assert!(copy.is_file());
        assert!(host.view().is_some_and(|view| view["dirty"] == false && view["path"] == copy.display().to_string()), "saved");
        // A file that cannot be written leaves the draft unsaved, and says why.
        let blocked = document.with_file_name("missing").join("deeper");
        std::fs::write(document.with_file_name("missing"), b"a file, not a folder").unwrap();
        assert!(ask(&mut host, &events, "pulse_save", json!({"path": blocked.display().to_string()}), None).unwrap_err().contains("Cannot save"));
        assert_eq!(host.editor.path, copy.display().to_string(), "still the file it was saved to");
    }

    /// What is given while a file is being written waits for that, in order: each save has what was given before it and no
    /// more. A look is answered at once, and says nothing is saved yet.
    #[test]
    fn what_is_given_while_a_file_is_written_waits_for_it() {
        let (mut host, events, document) = host("in_order");
        ask(&mut host, &events, "pulse_open", json!({"path": document.display().to_string(), "discard_changes": true}), None).unwrap();
        let (one, two) = (document.with_file_name("one.json"), document.with_file_name("two.json"));
        let edit = |repeats: u64| ("pulse_edit", json!({"edit": "run_repeats", "repeats": repeats}));
        let save = |path: &Path| ("pulse_save", json!({"path": path.display().to_string()}));
        let given = [edit(2), save(&one), edit(3), save(&two), save(&document.join("no folder")), edit(4), ("pulse_open", json!({"path": one.display().to_string()}))];
        let now: Vec<bool> = given.iter().zip(1..).map(|((action, command), request)| matches!(host.command(action, command, false, request, None), Handled::Now(_))).collect();
        assert_eq!(now, [true, false, false, false, false, false, false]);
        let Handled::Now(Ok(state)) = host.command("pulse_state", &json!({}), false, 9, None) else { panic!("a look waits for nothing") };
        assert_eq!((&state["path"], &state["dirty"]), (&json!(document.display().to_string()), &json!(true)));
        let told = replies(&mut host, &events, 6);
        assert_eq!(told.iter().map(|(request, result)| (*request, result.is_ok())).collect::<Vec<_>>(), [(2, true), (3, true), (4, true), (5, false), (6, true), (7, false)], "{told:?}");
        let saved = |path: &Path| zlc_pulse::codec::read_pulse_document(path).unwrap().0.run_repeats;
        assert_eq!((saved(&one), saved(&two)), (2, 3));
        let state = ask(&mut host, &events, "pulse_state", json!({}), None).unwrap();
        assert_eq!((&state["path"], &state["dirty"], &state["authored"]["run_repeats"]), (&json!(two.display().to_string()), &json!(true), &json!(4)));
    }

    /// A play given while a Subpulse's file is being written plays what was saved, and none after a Stop: that waits for nothing.
    #[test]
    fn a_play_given_while_a_file_is_written_plays_it_or_is_ended_by_a_stop() {
        let (mut host, events, document) = host("saved_and_played");
        let subpulse = with_subpulse(&document);
        let open = json!({"path": document.display().to_string(), "discard_changes": true});
        ask(&mut host, &events, "pulse_open", open, None).unwrap();
        ask(&mut host, &events, "pulse_subpulse", json!({"op": "open", "path": subpulse.display().to_string()}), None).unwrap();
        let period = ask(&mut host, &events, "pulse_state", json!({}), None).unwrap()["subpulse"]["draft"]["periods"][0]["period_id"].clone();
        for (duration, stop) in [(0.03, ""), (0.04, "pulse_stop"), (0.05, "stop_all")] {
            ask(&mut host, &events, "pulse_subpulse", json!({"op": "edit", "edit": "duration", "period_id": period, "value": duration, "unit": "s"}), None).unwrap();
            assert!(matches!(host.command("pulse_subpulse", &json!({"op": "save"}), false, 2, None), Handled::Later));
            assert!(matches!(host.command("pulse_fire", &json!({}), false, 3, None), Handled::Later));
            let mut told = Vec::new();
            match stop {
                "" => {}
                "stop_all" => assert_eq!(host.safe_actions.make_safe(), Vec::<String>::new()),
                _ => { host.command(stop, &json!({}), false, 4, None); told.extend(replies(&mut host, &events, 1)); assert_eq!(told[0], (4, Ok(json!({"stopped": true}))), "before the file is written"); }
            }
            while !told.iter().any(|(request, _)| *request == 3) { told.extend(replies(&mut host, &events, 1)); }
            let (saved, fired) = (told.iter().find(|(request, _)| *request == 2).unwrap(), told.iter().find(|(request, _)| *request == 3).unwrap());
            assert_eq!(saved.1, Ok(json!({"path": subpulse.display().to_string()})));
            if stop.is_empty() {
                assert!(fired.1.is_ok(), "{fired:?}");
                let plays = board(&host).applied().unwrap().unwrap().source.unwrap();
                assert_eq!(plays.periods[1].duration.to_f64(), duration, "what was saved");
                ask(&mut host, &events, "pulse_stop", json!({}), None).unwrap();
            } else { assert!(fired.1.as_ref().unwrap_err().ends_with(zlc_pulse::board::STOPPED), "{stop}: {fired:?}"); }
            assert_eq!(last_fire(&host).map(|(_, fate)| fate), Some(Fate::Safed), "{stop}");
        }
    }

    /// Closing, a file being written is written, and what waited for it is given back.
    #[test]
    fn the_windows_close_waits_for_the_file_being_written() {
        let (mut host, _events, document) = host("closing_file");
        let (free, held) = channel::<()>();
        host.files.run(move || { let _ = held.recv(); });
        host.command("pulse_new", &json!({}), false, 1, None);
        let file = document.with_file_name("last.json");
        host.command("pulse_save", &json!({"path": file.display().to_string()}), false, 2, None);
        host.command("pulse_page", &json!({"page": "Preview"}), false, 3, None);
        assert_eq!(host.shutdown(), [3]);
        assert!(host.shutdown().is_empty() && !host.shut_down());
        drop(free);
        host.await_shutdown();
        assert!(file.is_file() && host.shut_down());
    }

    #[test]
    fn native_scan_plugin_and_real_board_keep_tables_out_of_python_receipts() {
        use zlc_core::{DType,OwnedBuffer};
        use zlc_core::control::Origin;
        use zlc_core::dataset::{DataBlock,Validity};
        use zlc_core::runtime::{Bundle,Declaration,Input,Runtime,Storage};
        use zlc_core::schema::{Axis,Coordinates,DatasetSchema,Domain,ValueSchema,ValidityContract};
        use zlc_plugin_host::{HostConfig,RunRequest};
        let Some(python)=std::env::var_os("ZLC_PLUGIN_PYTHON") else { return };
        let (pulse,_events,document)=host("native_scan_bridge");
        claim(&pulse,&["scan"]);
        let root=PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let runtime=Runtime::new();
        let (sender,plugin_events)=channel(); let sender=Mutex::new(sender);
        // As the window's loop is reached: through the desk, which answers the board's commands itself.
        let desk=pulse.desk.clone();
        let plugins=PluginHost::new(HostConfig {python:python.into(),python_path:vec![root.join("../../science/src"),root.join("../zlc-plugin-host/tests/plugins")],
            packages:vec!["zlc_test_plugins".into()],memory_limit_mib:Some(3072)},runtime.clone(),SafeActions::new(),
            move|event|{if let Some(event)=desk.hears(event){let _=sender.lock().unwrap().send(event);}}).unwrap();
        crate::plugin_services::install(&plugins).unwrap();
        pulse.desk.set_plugins(Some(plugins.clone()));
        let singleton=Domain::new(vec![1],vec![],vec![]).unwrap();
        let site=Axis::new("site".into(),"site".into(),"coordinate".into(),Coordinates::Index {origin:0,len:1},None,None,None,None).unwrap();
        let schema=DatasetSchema::new(singleton.clone(),singleton,Domain::dense(vec![1],vec![site]).unwrap(),
            ValueSchema::new(DType::U16,None,None,ValidityContract::Value).unwrap()).unwrap();
        let source=runtime.begin("camera",vec![Declaration {signal:"source".into(),schema:schema.clone(),storage:Storage::Latest}],json!({})).unwrap();
        plugins.open("scan","native_scan",json!({}),json!({})).unwrap();
        let spec=json!({"axes":[{"port":"pulse:param:duration:long_before","identity":"duration:long_before","label":"Before","unit":"s",
            "values":[0.000200003,0.000300007],"coordinate_of":null,"host_advanced":false}],"scan_repeats":2,"run_repeats":2,"pulse_path":document});
        let run=plugins.start_run("scan",RunRequest {prepared:None,device_labels:Default::default(),device_units:Default::default(),devices:Default::default(),shared: Default::default(), reads: Default::default(),
            values:json!({"spec":spec.to_string(),"mode":"seamless","configure_first":true,"effective_inner":""}),origin:Origin::Operator,
            resources:json!({}),source_signal:Some("source".into()),run_directory:None,outputs:[("scan".into(),"output".into())].into(),record_devices:false}).unwrap();
        // The FIRE is followed by its shots, as a camera it triggers would deliver them.
        let mut fired=false;
        let (outcome,result,error)=loop {
            if !fired && board(&pulse).last_fire().is_some() {
                fired=true;
                for ordinal in 0..8 {
                    let data=DataBlock::new(schema.clone(),OwnedBuffer::from_vec(vec![ordinal as u16]).into(),Validity::Uniform(true),None).unwrap();
                    runtime.commit(&source,&Bundle {inputs:vec![Input::Event {signal:"source".into(),ordinal,data,origin:None,shot_time:None}],
                        metadata:json!({}),parents:vec![]}).unwrap();
                }
            }
            match plugin_events.recv_timeout(Duration::from_millis(20)) {
                Ok(HostEvent::RunFinished {run:id,outcome,result,error,..}) if id==run=>break(outcome,result,error),
                Ok(HostEvent::Request {op,params,..}) => panic!("the window was asked {op} {params}: the desk answers the board's commands"),
                Ok(HostEvent::Failed {reason,..})=>panic!("plugin failed: {reason}"),
                _=>{},
            }
        };
        assert_eq!(outcome,"completed","{error:?}"); assert!(fired);
        assert_eq!(result,json!({"points":2,"shots":8}));
        let output=runtime.signals().into_iter().find(|signal|&*signal.signal=="output").unwrap();
        let latest=runtime.read_latest(&output.generation,"output").unwrap();
        assert_eq!(latest.canonical().unwrap().written_cells(),8);
        assert_eq!(latest.run().metadata["device_snapshots"]["sequencer"]["program"]["rows"].as_array().unwrap().len(),2);
        assert_ne!(latest.run().metadata["plan"]["axes"][0]["values"][0],json!(0.000200003));
        plugins.shutdown(); let mut pulse=pulse; pulse.shutdown();
    }

    /// The Seamless Scan's build sweeping a bracket's repeat count, an API parameter, from 1 to 3
    /// in five points (1, 1.5, 2, 2.5, 3 as written) on the virtual board: it runs, the counts
    /// played are whole (1, 2, 3; the points the count's grid made one play once), the editor says
    /// so, and the dataset's coordinates and the run record are those counts. A duration linked to
    /// the count by x * 0.1 ms (0.30000000000000004 at 3 in floats) is recorded, bit for bit, as
    /// the duration the binding layer wrote into the pulse each point played.
    #[test]
    fn a_repeat_count_swept_through_fractions_plays_and_records_whole_counts() {
        use zlc_core::{DType,OwnedBuffer};
        use zlc_core::control::Origin;
        use zlc_core::dataset::{DataBlock,Validity};
        use zlc_core::runtime::{Bundle,Declaration,Input,Runtime,Storage};
        use zlc_core::schema::{Axis,Coordinate,Coordinates,DatasetSchema,Domain,DomainRole,ValueSchema,ValidityContract};
        use zlc_plugin_host::{HostConfig,RunRequest};
        let Some(python)=std::env::var_os("ZLC_PLUGIN_PYTHON") else { return };
        let (pulse,_events,document)=host("repeat_count_scan");
        // The template with a bracket over its middle periods, its count an API parameter.
        let mut file: Value=serde_json::from_str(&std::fs::read_to_string(&document).unwrap()).unwrap();
        file["brackets"]=json!([{"bracket_id":"loop","start_period_id":"long_before","end_period_id":"long_after","count":2,"name":"Loop"}]);
        file["bindings"].as_array_mut().unwrap().push(json!({"field_ref":{"kind":"bracket_count","period_id":null,"port":null,"bracket_id":"loop"},
            "unit":"count","scan":false,"source":"api","config_key":""}));
        std::fs::write(&document,serde_json::to_string_pretty(&file).unwrap()).unwrap();
        claim(&pulse,&["scan"]);
        let root=PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let runtime=Runtime::new();
        let (sender,plugin_events)=channel(); let sender=Mutex::new(sender);
        let desk=pulse.desk.clone();
        let plugins=PluginHost::new(HostConfig {python:python.into(),python_path:vec![root.join("../../science/src"),root.join("../zlc-plugin-host/tests/plugins")],
            packages:vec!["zlc_test_plugins".into()],memory_limit_mib:Some(3072)},runtime.clone(),SafeActions::new(),
            move|event|{if let Some(event)=desk.hears(event){let _=sender.lock().unwrap().send(event);}}).unwrap();
        crate::plugin_services::install(&plugins).unwrap();
        pulse.desk.set_plugins(Some(plugins.clone()));
        let singleton=Domain::new(vec![1],vec![],vec![]).unwrap();
        let site=Axis::new("site".into(),"site".into(),"coordinate".into(),Coordinates::Index {origin:0,len:1},None,None,None,None).unwrap();
        let schema=DatasetSchema::new(singleton.clone(),singleton,Domain::dense(vec![1],vec![site]).unwrap(),
            ValueSchema::new(DType::U16,None,None,ValidityContract::Value).unwrap()).unwrap();
        let source=runtime.begin("camera",vec![Declaration {signal:"source".into(),schema:schema.clone(),storage:Storage::Latest}],json!({})).unwrap();
        plugins.open("scan","native_scan",json!({}),json!({})).unwrap();
        let shots=2;
        let plan=json!({"axes":[{"port":"api:bracket_count:loop","unit":"count","values":[],"range":{"start":1,"stop":3,"count":5},"mode":"range","value_text":"",
            "link_enabled":true,"links":[{"port":"api:duration:short","mode":"formula","formula":"x * 0.1","unit":"ms"}]}]});
        let spec=json!({"pulse_path":document,"draft":{"plan":plan.to_string(),"api_values":"","repeats":1,"shots_per_point":shots}});
        let run=plugins.start_run("scan",RunRequest {prepared:None,device_labels:Default::default(),device_units:Default::default(),devices:Default::default(),shared: Default::default(), reads: Default::default(),
            values:json!({"spec":spec.to_string(),"mode":"authored","configure_first":true,"effective_inner":""}),origin:Origin::Operator,
            resources:json!({}),source_signal:Some("source".into()),run_directory:None,outputs:[("scan".into(),"output".into())].into(),record_devices:false}).unwrap();
        // Each FIRE is followed by its shots, as a camera it triggers would deliver them; the count each played.
        let (mut seen,mut ordinal,mut played,mut short)=(None,0,Vec::new(),Vec::new());
        let (outcome,result,error)=loop {
            let fired=board(&pulse).last_fire().and_then(|last|last.command_id);
            if fired.is_some() && fired!=seen {
                seen=fired;
                let held=board(&pulse).applied().unwrap().unwrap().source.unwrap();
                played.push(held.brackets.iter().find(|bracket|bracket.bracket_id=="loop").unwrap().count);
                short.push(zlc_pulse::binding::pulse_field_value(&held,&zlc_pulse::model::FieldRef::duration("short"),"ms").unwrap());
                for _ in 0..shots {
                    let data=DataBlock::new(schema.clone(),OwnedBuffer::from_vec(vec![ordinal as u16]).into(),Validity::Uniform(true),None).unwrap();
                    runtime.commit(&source,&Bundle {inputs:vec![Input::Event {signal:"source".into(),ordinal,data,origin:None,shot_time:None}],
                        metadata:json!({}),parents:vec![]}).unwrap();
                    ordinal+=1;
                }
            }
            match plugin_events.recv_timeout(Duration::from_millis(20)) {
                Ok(HostEvent::RunFinished {run:id,outcome,result,error,..}) if id==run=>break(outcome,result,error),
                Ok(HostEvent::Request {op,params,..}) => panic!("the window was asked {op} {params}: the desk answers the board's commands"),
                Ok(HostEvent::Failed {reason,..})=>panic!("plugin failed: {reason}"),
                _=>{},
            }
        };
        assert_eq!(outcome,"completed","{error:?}");
        assert_eq!(played,[1,2,3],"the counts the board played");
        assert_eq!((&result["points"],&result["shots"],&result["values"]),(&json!(3),&json!(6),&json!([1.0,2.0,3.0])),"{result}");
        assert_eq!(result["played"],json!({"first":1.0,"last":3.0,"count":3,"written":5,"moved":2,"distinct":3}),"the editor says what plays");
        let output=runtime.signals().into_iter().find(|signal|&*signal.signal=="output").unwrap();
        let latest=runtime.read_latest(&output.generation,"output").unwrap();
        let stored=latest.canonical().unwrap();
        let axis=stored.schema().domain(DomainRole::Point).axis("scan.bracket_count:loop").unwrap();
        assert_eq!((0..3).map(|index|axis.coordinate(index)).collect::<Vec<_>>(),[1.0,2.0,3.0].map(|count|Some(Coordinate::Real(count))),
            "the coordinates are the counts played");
        assert_eq!(latest.run().metadata["plan"]["axes"][0]["values"],json!([1.0,2.0,3.0]),"and so is the run record's plan");
        // The linked duration: what the binding layer wrote, the dataset's coordinate and the run record's value, bit for bit.
        let bits=|values: &[f64]| values.iter().map(|value|value.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&short),bits(&[0.1,0.2,0.3]),"the durations the board played, in ms");
        let linked=stored.schema().domain(DomainRole::Point).axis("scan.duration:short").unwrap();
        let recorded: Vec<f64>=(0..3).map(|index|match linked.coordinate(index) { Some(Coordinate::Real(value))=>value, other=>panic!("{other:?}") }).collect();
        assert_eq!(bits(&recorded),bits(&short),"the coordinates are the durations played");
        let planned: Vec<f64>=latest.run().metadata["plan"]["axes"][1]["values"].as_array().unwrap().iter().map(|value|value.as_f64().unwrap()).collect();
        assert_eq!(bits(&planned),bits(&short),"and so are the run record's");
        plugins.shutdown(); let mut pulse=pulse; pulse.shutdown();
    }

    /// A plugin host for a test of runs that watch the board, its events (as the window would hear
    /// them, past the desk) in a channel.
    fn watching_host(pulse: &PulseHost, python: std::ffi::OsString) -> (PluginHost, Receiver<HostEvent>) {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let (sender, plugin_events) = channel(); let sender = Mutex::new(sender);
        let desk = pulse.desk.clone();
        let plugins = PluginHost::new(zlc_plugin_host::HostConfig { python: python.into(), python_path: vec![root.join("../../science/src"), root.join("../zlc-plugin-host/tests/plugins")],
            packages: vec!["zlc_test_plugins".into()], memory_limit_mib: Some(3072) }, zlc_core::runtime::Runtime::new(), SafeActions::new(),
            move |event| { if let Some(event) = desk.hears(event) { let _ = sender.lock().unwrap().send(event); } }).unwrap();
        crate::plugin_services::install(&plugins).unwrap();
        pulse.desk.set_plugins(Some(plugins.clone()));
        (plugins, plugin_events)
    }

    fn start(plugins: &PluginHost, instance: &str, values: Value) -> String {
        plugins.start_run(instance, zlc_plugin_host::RunRequest { prepared: None, device_labels: Default::default(), device_units: Default::default(), devices: Default::default(),
            shared: Default::default(), reads: Default::default(), values, origin: zlc_core::control::Origin::Operator, resources: json!({}), source_signal: None,
            run_directory: None, outputs: Default::default(), record_devices: false }).unwrap()
    }

    /// The desk's watch threads end once their runs have (none is left waiting for a board change).
    fn no_watch_left(pulse: &PulseHost) {
        let until = std::time::Instant::now() + Duration::from_secs(10);
        while pulse.desk.watching() > 0 { assert!(std::time::Instant::now() < until, "a watch outlived its run"); std::thread::sleep(Duration::from_millis(10)); }
    }

    /// A run that watches a lane's schedule (ctx.watch) asks once; each later change reaches it as
    /// the board makes it -- a FIRE played meanwhile is told without the run asking again -- and its
    /// watch ends with it, not at the board's next change.
    #[test]
    fn a_watching_run_is_told_each_play_without_asking() {
        let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else { return };
        let (pulse, _events, document) = host("watch");
        claim(&pulse, &["scan#1"]);
        // A first play, so the lane that rises in this pulse is known.
        let first = run_asks(&pulse, "scan#1", "pulse_run", played(&document, 1)).unwrap();
        run_asks(&pulse, "scan#1", "pulse_wait_done", json!({"command_id": first["command_id"], "timeout_seconds": 30})).unwrap();
        let counts = board(&pulse).trigger_counts().unwrap().1.unwrap();
        let lane = board(&pulse).trigger_lanes()[counts.iter().position(|count| *count > 0).unwrap()].0.clone();
        let (plugins, plugin_events) = watching_host(&pulse, python);
        plugins.open("camera", "watcher", json!({}), json!({})).unwrap();
        plugins.open("fire", "fire_watcher", json!({}), json!({})).unwrap();
        claim(&pulse, &["fire"]);
        let run = start(&plugins, "camera", json!({"lane": lane}));
        let (mut watched, mut fired) = (None, None);
        while watched.is_none() || fired.is_none() {
            match plugin_events.recv_timeout(Duration::from_secs(30)).expect("a run event") {
                HostEvent::Request { op, params, .. } => panic!("the window was asked {op} {params}: the desk answers the schedule"),
                // Watching: another run plays the board, and nobody asks it what.
                HostEvent::RunReady { run: id, .. } if id == run => { start(&plugins, "fire", json!({"document": document.display().to_string(), "repeats": 1})); }
                HostEvent::RunFinished { run: id, outcome, result, error, .. } => {
                    assert_eq!(outcome, "completed", "{error:?}");
                    *if id == run { &mut watched } else { &mut fired } = Some(result);
                }
                HostEvent::Failed { reason, .. } => panic!("plugin failed: {reason}"),
                _ => {}
            }
        }
        let (result, fired) = (watched.unwrap(), fired.unwrap());
        assert_eq!(result["states"][0], "done", "answered with what the board held when the watch began");
        assert_eq!((result["states"].as_array().unwrap().last().unwrap(), &result["command_id"]), (&json!("playing"), &fired["command_id"]), "{result} {fired}");
        assert_eq!(result["points"], 1);
        no_watch_left(&pulse);
        plugins.shutdown(); let mut pulse = pulse; pulse.shutdown();
    }

    /// A run that watches its FIRE's report is told it when the board has it (nobody polls); one stopped meanwhile,
    /// with the board made safe at once (Stop all), leaves by its Stop, and no wait outlives it.
    #[test]
    fn a_run_is_told_its_report_and_its_wait_ends_with_it() {
        let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else { return };
        let (pulse, _events, document) = host("done_watch");
        claim(&pulse, &["fire"]);
        let (plugins, plugin_events) = watching_host(&pulse, python);
        plugins.open("fire", "fire_watcher", json!({}), json!({})).unwrap();
        let finished = |run: &str, stop: bool| loop {
            match plugin_events.recv_timeout(Duration::from_secs(30)).expect("a run event") {
                HostEvent::Request { op, params, .. } => panic!("the window was asked {op} {params}: the desk answers the board's commands"),
                HostEvent::RunReady { run: id, .. } if id == run && stop => { plugins.stop_run("fire", &id).unwrap(); board(&pulse).safe().unwrap(); }
                HostEvent::RunFinished { run: id, outcome, result, error, .. } if id == run => break (outcome, result, error),
                HostEvent::Failed { reason, .. } => panic!("plugin failed: {reason}"),
                _ => {}
            }
        };
        let run = start(&plugins, "fire", json!({"document": document.display().to_string(), "repeats": 1}));
        let (outcome, result, error) = finished(&run, false);
        assert_eq!((outcome.as_str(), &result["status"]), ("completed", &json!("done")), "{error:?} {result}");
        assert!(matches!(last_fire(&pulse), Some((id, Fate::Reported(_))) if result["command_id"] == id), "{result}");
        no_watch_left(&pulse);
        let run = start(&plugins, "fire", json!({"document": document.display().to_string(), "repeats": 0}));
        let (_, result, _) = finished(&run, true);
        assert_eq!((&result["first_done"], &result["error"]), (&json!(false), &json!("cancelled")));
        no_watch_left(&pulse);
        plugins.shutdown(); let mut pulse = pulse; pulse.shutdown();
    }

    /// A run whose process dies while what it fired plays, without end, leaves the board SAFE: its end is told
    /// as any run's is, by the plugin host.
    #[test]
    fn a_run_lost_with_its_process_leaves_the_board_safe() {
        let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else { return };
        let (pulse, events, document) = host("lost_fire");
        claim(&pulse, &["fire"]);
        let (plugins, plugin_events) = watching_host(&pulse, python);
        plugins.open("fire", "fire_watcher", json!({}), json!({})).unwrap();
        plugins.open("echo", "test.echo", json!({}), json!({})).unwrap();
        let run = start(&plugins, "fire", json!({"document": document.display().to_string(), "repeats": 0}));
        let next = || plugin_events.recv_timeout(Duration::from_secs(30)).expect("a host event");
        while !matches!(next(), HostEvent::RunReady { run: id, .. } if id == run) {}
        let (fire, fate) = last_fire(&pulse).unwrap();
        assert_eq!(fate, Fate::Playing, "it plays");
        assert!(plugins.spi("echo", "crash", json!([]), json!({}), Duration::from_secs(10)).is_err());
        let (over, outcome) = loop { if let HostEvent::RunFinished { run, outcome, .. } = next() { break (run, outcome); } };
        assert_eq!((over, outcome.as_str()), (run, "failed"));
        loop {
            if let PulseEvent::Log { line, .. } = events.recv_timeout(Duration::from_secs(30)).expect("the SAFE") { assert!(line.contains("ZLC SAFE after fire"), "{line}"); break; }
        }
        assert_eq!(last_fire(&pulse), Some((fire, Fate::Safed)));
        no_watch_left(&pulse);
        plugins.shutdown(); let mut pulse = pulse; pulse.shutdown();
    }

    /// What a run asked of the board and was not carried out by its end, or by when it was told to stop, is not carried
    /// out after that: here its FIRE waits for the window's claims, which the window states once its process has died, or
    /// the operator has stopped it (it then ends as stopped).
    #[test]
    fn a_run_that_is_over_or_told_to_stop_fires_nothing_more() {
        let Some(python) = std::env::var_os("ZLC_PLUGIN_PYTHON") else { return };
        let (pulse, _events, document) = host("late_fire");
        let (plugins, plugin_events) = watching_host(&pulse, python);
        plugins.open("echo", "test.echo", json!({}), json!({})).unwrap();
        let waiting = || {
            let run = start(&plugins, "fire", json!({"document": document.display().to_string(), "repeats": 0}));
            let until = std::time::Instant::now() + Duration::from_secs(30);
            while lock(&pulse.desk.0.held).parked.is_empty() { assert!(std::time::Instant::now() < until, "it asks for its FIRE"); std::thread::sleep(Duration::from_millis(5)); }
            run
        };
        let ended = |run: &str| loop {
            if let HostEvent::RunFinished { run: over, outcome, error, .. } = plugin_events.recv_timeout(Duration::from_secs(30)).expect("its end") { if over == run { break (outcome, error); } }
        };
        plugins.open("fire", "fire_watcher", json!({}), json!({})).unwrap();
        let run = waiting();
        plugins.stop_run("fire", &run).unwrap();
        claim(&pulse, &["fire"]);
        assert_eq!(ended(&run), ("stopped".to_owned(), None), "its Stop is no failure of its FIRE");
        assert_eq!(board(&pulse).last_fire(), None, "told to stop, it plays no more");
        assert!(lock(&pulse.desk.0.runs).is_empty());
        lock(&pulse.desk.0.held).claims = None;
        let run = waiting();
        assert!(plugins.spi("echo", "crash", json!([]), json!({}), Duration::from_secs(10)).is_err());
        assert_eq!(ended(&run).0, "failed");
        claim(&pulse, &["fire"]);
        let (sender, drained) = channel();
        pulse.desk.device_lane().run(move || { let _ = sender.send(()); });
        drained.recv_timeout(Duration::from_secs(30)).unwrap();
        assert_eq!(board(&pulse).last_fire(), None, "nobody is left to end that pulse");
        assert!(lock(&pulse.desk.0.runs).is_empty(), "and nothing of it is kept");
        plugins.shutdown(); let mut pulse = pulse; pulse.shutdown();
    }
}
