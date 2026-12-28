//! AI clients on the instrument's one command queue.
//!
//! A call that comes through the door (`zlc_bus::door`) becomes the same command
//! event the window sends, marked with its origin; the window's validation, queue
//! and completion path then run unchanged, and the call is answered when the
//! instrument state reports that request settled. Queries are answered from the
//! accepted state, the runtime and the last accepted front of each panel.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use serde_json::{Map, Value, json};
use zlc_bus::catalog::{GetState, ListRuns, ListSignals, RunMilestone, RunRef, StateSection, Timeout, Wait};
use zlc_bus::door::{self, Host, ToolOutput};
use zlc_core::control::Origin;
use zlc_core::rows::{self, line};
use zlc_core::runtime::{Moment, PublicationKey, Runtime, Seen, SignalDescription, Stale};
use zlc_core::schema::{DatasetSchema, DomainRole};
use zlc_workbench::{Due, Known, Rests, Workbench, held, split_signal};
use zlc_workbench::workspace::{LAYOUTS, PULSES, file_named};

use crate::readers::{self, Taken};

/// First request id given to remote commands; the window counts up from 1.
pub const FIRST_REMOTE_REQUEST: u64 = 8_000_000_000_000_000;

pub type Reply = mpsc::Sender<Result<ToolOutput, String>>;

/// One tool call travelling into the event loop.
pub struct RemoteCall { pub origin: Origin, pub name: String, pub params: Value, pub reply: Reply }

/// A client's call the program is still to take up: it does once what the call is of is there. `then`: what there was, as
/// it was asked, of the signal it reads or its panel shows; `until`: when it is told what is missing instead.
pub struct Early { pub call: RemoteCall, pub then: Moment, pub until: Instant }

impl Early {
    pub fn new(call: RemoteCall, then: Moment) -> Self { Self { call, then, until: Instant::now() + Timeout::default().0 } }
}

/// Whether what a call is answered with is what a panel shows.
pub fn reads_a_panel(name: &str) -> bool { matches!(name, "get_panel_image" | "get_fit" | "save") }

/// Whether a call is taken up now, later, or never; and why not now.
#[derive(Debug, PartialEq)]
pub enum Turn { Now, Later(String), Never(String) }

/// A panel that goes on to show `signal`, and what it has come to: the publication its picture is of, the one it was last
/// given to show, which it may not have been able to, and what it says of itself (`error`, `says`).
pub struct Shown<'a> { pub panel: &'a str, pub signal: &'a str, pub shows: Option<&'a Seen>, pub given: Option<&'a Seen>,
                       pub error: Option<&'a str>, pub says: Option<&'a str> }

impl Shown<'_> {
    /// Whether it is read now: once it shows all there was of its signal as it was asked (`then`).
    pub fn read(&self, runtime: &Runtime, then: &Moment, rests: &Rests) -> Turn {
        let [shows, given] = [self.shows, self.given].map(|seen| seen.filter(|seen| *seen.key.signal == *self.signal));
        let (panel, signal, why) = (self.panel, self.signal, |said: Option<&str>| said.map(|said| format!(": {said}")).unwrap_or_default());
        if !runtime.behind(signal, shows, then) {
            if shows.is_none() && self.shows.is_some() { return Turn::Never(format!("{panel} shows nothing of {signal} yet{}", why(self.error.or(self.says)))); }
            return Turn::Now;
        }
        if self.error.is_some() && !runtime.behind(signal, given, then) { return Turn::Never(format!("{panel} cannot show the newest of {signal}{}", why(self.error))); }
        if let Some(still) = rests(panel) { return Turn::Never(format!("{panel} does not show the newest of {signal}: {still}")); }
        owed(runtime, signal, rests).unwrap_or_else(|| Turn::Later(format!("{panel} does not show yet what there was of {signal} when it was asked")))
    }
}

/// `read_signal`: what there is of the signal, held, once that is all there was as it was asked (`then`); else when it will
/// be, and what is missing. Of a run that is named, whatever there is. `failed`: why who is to publish a signal does not.
pub fn taken(runtime: &Runtime, params: &Value, then: &Moment, rests: &Rests, failed: &dyn Fn(&str) -> Option<String>) -> Result<Taken, Turn> {
    let asked = readers::asked(params).map_err(Turn::Never)?;
    let latest = readers::latest(runtime, &asked, failed);
    let seen = latest.as_ref().ok().map(|(_, publication)| publication.seen());
    if asked.generation.is_none() && runtime.behind(&asked.signal, seen.as_ref(), then) {
        return Err(owed(runtime, &asked.signal, rests).unwrap_or_else(|| Turn::Later(format!("{} is not as far yet as it was when it was asked", asked.signal))));
    }
    latest.and_then(|latest| Taken::of(runtime, asked, latest)).map_err(Turn::Never)
}

/// When what `signal` lacks comes (`Runtime::awaited`), and what that is; None: it lacks nothing. What a panel makes as it
/// draws comes never while that draws nothing.
fn owed(runtime: &Runtime, signal: &str, rests: &Rests) -> Option<Turn> {
    let (awaited, source) = runtime.awaited(signal)?;
    let stands = runtime.newest(signal).map(|key| format!(". What there is of {signal} until then: read_signal {{signal, generation: \"{}\"}}", key.generation.as_uuid())).unwrap_or_default();
    if let Some(still) = held(runtime, &awaited, &[], rests).into_iter().find(|still| still.0 == awaited) { return Some(Turn::Never(still.1 + &stands)); }
    Some(Turn::Later(match source {
        None => format!("A run that is to publish {awaited} was started and has published nothing of it yet"),
        Some(source) => format!("{awaited} is still being made of the newest of {source}"),
    } + " (wait {signal} ends once there is more)" + &stands))
}

/// What is said beside the data of `signal` when they are not of the last run, or may not be ([`Runtime::stale`]).
pub fn stale(runtime: &Runtime, signal: &str) -> Option<String> {
    Some(match runtime.stale(signal)? {
        Stale::Unpublished(of) => format!("The run started last of what publishes {of} has published nothing of it: this was made before."),
        Stale::Left { signal, source } => {
            let node = split_signal(&signal).map_or("its node", |(node, _)| node);
            format!("{signal} was made of an earlier run of {source} than the last: start {node} to make it anew.")
        }
        Stale::Sourceless { signal, source } => format!("There is nothing now of {source} to make {signal} anew of: this was made before."),
    })
}

/// What the application answers the call `name`, however long that takes: whoever asked decides how long to wait.
pub fn answered(name: &str, answer: &mpsc::Receiver<Result<ToolOutput, String>>) -> Result<ToolOutput, String> {
    answer.recv().unwrap_or_else(|_| Err(format!("{name} was dropped without an answer; whether it was done is not known: read the state before doing it again.")))
}

/// `ending`: whether the instrument is closing.
struct DesktopHost { send: Mutex<Box<dyn Fn(RemoteCall) -> Result<(), String> + Send>>, ending: Arc<AtomicBool>, root: PathBuf }

impl Host for DesktopHost {
    fn identity(&self) -> Map<String, Value> {
        let closing = self.ending.load(Ordering::Acquire).then(|| ("closing".to_owned(), json!(true)));
        [("workspace".to_owned(), json!(self.root))].into_iter().chain(closing).collect()
    }
    fn call(&self, origin: Origin, name: &str, params: Value) -> Result<ToolOutput, String> {
        // Files and the plot tables are read here, never on the window's turn.
        match name {
            "list_files" => return readers::list_files(&self.root, &params),
            "read_file" => return readers::read_file(&self.root, &params),
            "plot_catalog" => return readers::plot_catalog(&params),
            _ => {}
        }
        let (reply, answer) = mpsc::channel();
        (self.send.lock().map_err(|_| "instrument is shutting down")?)(RemoteCall { origin, name: name.to_owned(), params, reply })?;
        answered(name, &answer)
    }
}

/// Open this program's door to AI clients; `operate`: whether they may change anything, as its operator has it.
pub fn open_door(kind: door::Kind, send: impl Fn(RemoteCall) -> Result<(), String> + Send + 'static, operate: Arc<AtomicBool>, ending: Arc<AtomicBool>, root: PathBuf)
                 -> Result<(), String> {
    door::open(&zlc_core::checkout::local_root(), kind, std::process::id(), Arc::new(DesktopHost { send: Mutex::new(Box::new(send)), ending, root }), operate)
        .map_err(|error| format!("The door for AI clients: {error}"))
}

/// The files the command `name` names are the workspace's, as a node's field names one ([`file_named`]).
pub fn workspace_paths(name: &str, params: &mut Value, root: &Path) {
    let Some(object) = params.as_object_mut() else { return };
    for key in ["path", "document"] {
        let Some(Value::String(file)) = object.get_mut(key) else { continue };
        let folder = match (name, key) {
            _ if file.is_empty() => continue,
            (_, "document") | ("pulse_open" | "pulse_save", _) => PULSES,
            ("read_layout" | "load_layout" | "save_layout", _) => LAYOUTS,
            _ => "",
        };
        *file = file_named(root, folder, file).display().to_string();
    }
}

/// Whether what a call names is there, whatever it is to do with it: a panel (one of an `order` too), a logic node or a
/// device that somebody has. One that nobody has is refused here, in one way.
pub fn named(params: &Value, panel: &dyn Fn(&str) -> bool, node: &dyn Fn(&str) -> bool, device: &dyn Fn(&str) -> bool) -> Result<(), String> {
    for (things, field, has) in [(&PANELS, "panel", panel), (&PANELS, "order", panel), (&NODES, "node", node), (&DEVICES, "device", device)] {
        let named = params[field].as_str().into_iter().chain(params[field].as_array().into_iter().flatten().filter_map(Value::as_str));
        if let Some(gone) = named.into_iter().find(|named| !has(named)) { return Err(things.none(gone)); }
    }
    Ok(())
}

/// The row of a panel, in whichever window's state it is.
pub fn row<'a>(mut states: impl Iterator<Item = &'a Value>, panel: &str) -> Option<&'a Value> {
    states.find_map(|state| state["panels"].as_array()?.iter().find(|row| row["id"] == panel))
}

/// The command a tool call becomes; `row`: of the panel it is for, as that is shown.
pub fn command_for(call: &RemoteCall, id: u64, row: Option<&Value>, root: &Path) -> Result<Value, String> {
    let mut command = call.params.clone();
    workspace_paths(&call.name, &mut command, root);
    let object = command.as_object_mut().ok_or("tool arguments must be an object")?;
    if matches!(call.name.as_str(), "open" | "save_layout" | "load_layout" | "save_apparatus" | "load_apparatus" | "pulse_open")
        && object.get("path").is_none_or(Value::is_null) {
        return Err(format!("{} needs a path: a remote client has no file dialog", call.name));
    }
    if call.name == "configure" { whole_settings(object, row)?; }
    object.insert("id".into(), json!(id));
    object.insert("action".into(), json!(call.name));
    object.insert("_origin".into(), json!(match &call.origin { Origin::Operator => "operator".to_owned(), Origin::Remote(name) => name.clone() }));
    Ok(command)
}

/// A panel's settings as the plot takes them, of what a client gave: a null is as if it were left out, but where it says
/// something itself (the automatic range, the overview), and an axis left out of the range is automatic.
fn whole_settings(settings: &mut Map<String, Value>, row: Option<&Value>) -> Result<(), String> {
    settings.retain(|name, given| !given.is_null() || matches!(name.as_str(), "viewport" | "facet_focus"));
    for name in ["fit", "binding"] {
        if let Some(given) = settings.get_mut(name).and_then(Value::as_object_mut) { given.retain(|_, value| !value.is_null()); }
    }
    if let Some(range) = settings.get_mut("viewport").and_then(Value::as_object_mut) {
        for axis in ["x", "y"] { range.entry(axis).or_insert(Value::Null); }
    }
    if let Some(selectors) = settings.get_mut("selectors") { *selectors = wire_selectors(selectors, row)?; }
    Ok(())
}

/// Remote selectors carry no revision; each kind's continues from the panel's.
fn wire_selectors(selectors: &Value, row: Option<&Value>) -> Result<Value, String> {
    let mut revisions: BTreeMap<String, u64> = BTreeMap::new();
    for selector in row.and_then(|row| row["target"]["selectors"].as_array()).into_iter().flatten() {
        if let (Some(kind), Some(revision)) = (selector["kind"].as_str(), selector["revision"].as_u64()) {
            let entry = revisions.entry(kind.to_owned()).or_default();
            *entry = (*entry).max(revision);
        }
    }
    let mut result = Vec::new();
    for selector in selectors.as_array().ok_or("selectors must be a list")? {
        let kind = selector["kind"].as_str().ok_or("selector kind")?;
        let revision = revisions.get(kind).copied().unwrap_or(0) + 1;
        result.push(json!({"kind": kind, "value": selector["value"], "facet_index": selector.get("facet_index").cloned().unwrap_or(Value::Null),
                           "revision": revision}));
    }
    Ok(Value::Array(result))
}

/// The origin a command event carries, removing the mark.
pub fn take_origin(command: &mut Value) -> Origin {
    match command.as_object_mut().and_then(|object| object.remove("_origin")) {
        Some(Value::String(name)) if name != "operator" => Origin::Remote(name),
        _ => Origin::Operator,
    }
}

/// A command's parameters as its schema sees them.
pub fn parameters(command: &Value) -> Value {
    let mut params = command.clone();
    if let Some(object) = params.as_object_mut() {
        object.retain(|key, _| key != "id" && key != "action" && !key.starts_with('_'));
    }
    params
}

/// A pending remote command. `panel`: the one its reply tells of, which it names or makes (`makes`); a Figure opened
/// (`opens`) is told with all of its own. `workbench`: the reply is the workbench's own result, not a panel summary.
/// `save`: a `save`, whose files already there are a refusal. `viewer`: the Figure Viewer it is of. `jobs`: its jobs for
/// the scientific worker that are not done yet, with all they make; `answer`: what it is told once they are. `change`:
/// what it changes once it is done. `note`: what is said beside what it reads (`stale`).
struct Pending { reply: Reply, panel: Option<String>, opens: bool, workbench: bool, save: bool, viewer: Option<u32>, jobs: u32, answer: Option<Result<ToolOutput, String>>,
                 change: Option<Value>, note: Option<String> }

/// What clients have asked and are still to be answered, by request; and for the end of the turn, which of it was refused
/// and what the last of it that was done has changed.
#[derive(Default)]
pub struct Asked { waiting: BTreeMap<u64, Pending>, pub refused: BTreeSet<u64>, pub changed: Option<Value> }

impl Asked {
    pub fn ask(&mut self, request: u64, call: &RemoteCall, note: Option<String>) { self.waiting.insert(request, Pending { note, ..pending(call) }); }
    fn of(&mut self, command: &Value) -> Option<&mut Pending> { command["id"].as_u64().and_then(|request| self.waiting.get_mut(&request)) }

    /// A job of the command is done, with all it makes; `failed`: why something of that is not made.
    pub fn made(&mut self, request: u64, failed: Option<String>) {
        let Some(entry) = self.waiting.get_mut(&request) else { return };
        entry.jobs = entry.jobs.saturating_sub(1);
        if let Some(why) = failed { entry.answer = Some(Err(format!("The panel is as asked, but not all it makes is there: {why}"))); }
        self.give(request);
    }

    /// Its answer goes to who asked once nothing more is made of the command; that it was refused, at once.
    fn give(&mut self, request: u64) {
        if self.waiting.get(&request).and_then(|entry| Some(entry.answer.as_ref()?.is_err() || entry.jobs == 0)) != Some(true) { return; }
        let Some(Pending { reply, answer: Some(answer), .. }) = self.waiting.remove(&request) else { return };
        let _ = reply.send(answer);
    }
}

/// The request, when it is a client's.
pub fn of_client(request: &Value) -> Option<u64> { request.as_u64().filter(|request| *request >= FIRST_REMOTE_REQUEST) }

/// The command, if it is a client's, makes `panel`: that one its reply tells of.
pub fn makes(asked: &mut Asked, command: &Value, panel: &str) {
    if let Some(pending) = asked.of(command) { pending.panel = Some(panel.to_owned()); }
}

/// What the command, if it is a client's, changes once it is done.
pub fn changes(asked: &mut Asked, command: &Value, change: Value) {
    if let Some(pending) = asked.of(command) { pending.change = Some(change); }
}

/// A job of the command goes to the scientific worker: if it is a client's, it is answered once all that makes is made.
pub fn works(asked: &mut Asked, command: &Value) {
    if let Some(pending) = asked.of(command) { pending.jobs += 1; }
}

/// The command, if it is a client's, is of the Figure Viewer `number`.
pub fn in_viewer(asked: &mut Asked, command: &Value, number: u32) {
    if let Some(pending) = asked.of(command) { pending.viewer = Some(number); }
}

/// A Figure Viewer's window has closed, or only its nodes are gone (`nodes`: another Figure is opened in it): what clients
/// still asked of it is answered.
pub fn viewer_gone(asked: &mut Asked, number: u32, nodes: bool) {
    asked.waiting.retain(|_, pending| {
        if pending.viewer != Some(number) || nodes && !pending.workbench { return true; }
        let _ = pending.reply.send(Err(if nodes { another_figure(number) } else { closed(&crate::windows::Kind::FigureViewer(number).key()) }));
        false
    });
}

/// Why something of a Figure Viewer will not be done: the Figure it was of has made way for another.
pub fn another_figure(number: u32) -> String { format!("Another Figure was opened in the window {}", crate::windows::Kind::FigureViewer(number).key()) }

fn closed(window: &str) -> String { format!("The window {window} was closed") }

/// Things a client names: what one is, its section, the key it is named by there, and where its row says what the
/// thing is and how it stands: its line in the list of everything.
struct Things { what: &'static str, section: &'static str, key: &'static str, line: &'static [&'static str] }
const NODES: Things = Things { what: "logic node", section: "logic", key: "node_id", line: &["/node_id", "/name", "/type_id", "/state", "/status",
    "/run/run", "/run/state", "/run/progress", "/run/request/request", "/run/request/title", "/run/error"] };
const DEVICES: Things = Things { what: "device", section: "devices", key: "instance_id", line: &["/instance_id", "/role", "/type_id", "/state", "/pending", "/error",
    "/close_failed", "/reconnecting", "/unopened_ports", "/claimed_by", "/held_by", "/published"] };
const PANELS: Things = Things { what: "panel", section: "panels", key: "id", line: &["/id", "/name", "/kind", "/binding/signal", "/fit/selected", "/fit/error",
    "/frozen", "/error", "/message"] };

impl Things {
    /// Nobody has one of this name.
    fn none(&self, named: &str) -> String { format!("No {} {named:?} (get_state names the {}s)", self.what, self.what) }

    fn rows(&self, document: &Value) -> Vec<Value> {
        if self.section == "panels" { panels(document) } else { document[self.section].as_array().cloned().unwrap_or_default() }
    }
}

/// A document's panels in the board's order, a row each: what the board says of one (its name, how often it is drawn) and
/// what its drawing says (what it shows, its fit). Until it is first drawn it has what the board says, an Edit's copy,
/// which is on no board, the other. Where the axes of its picture stand, each cell's of a grid, is for the window's
/// pointer on it: a client says what a gesture is to come to (`configure`).
fn panels(document: &Value) -> Vec<Value> {
    let (board, drawn) = (&document["board"], document["panels"].as_array().map_or(&[][..], Vec::as_slice));
    let entries = board["panels"].as_array().map_or(&[][..], Vec::as_slice);
    let mut rows: Vec<Value> = entries.iter().map(|entry| {
        let id = &entry["panel"];
        let (mut told, mut form) = (Map::from_iter([("id".to_owned(), id.clone())]), Map::new());
        for (key, value) in [Some(entry), drawn.iter().find(|row| row["id"] == *id)].into_iter().flatten().filter_map(Value::as_object).flatten() {
            match (key.as_str(), value) {
                ("panel", _) => {}
                (rows::FORM, Value::Object(own)) => form.extend(own.clone()),
                // Its title is the operator's, or none.
                _ => { told.entry(key).or_insert_with(|| value.clone()); }
            }
        }
        if let Some(why) = id.as_str().and_then(|id| board["frozen"].get(id)) { told.insert("frozen".into(), why.clone()); }
        told.insert(rows::FORM.into(), Value::Object(form));
        Value::Object(told)
    }).collect();
    rows.extend(drawn.iter().filter(|row| !entries.iter().any(|entry| entry["panel"] == row["id"])).cloned());
    for form in rows.iter_mut().filter_map(|row| row[rows::FORM].as_object_mut()) { form.remove("axes"); }
    rows
}

/// What `get_state` answers of the state as it is held: the live document (`live`), each open Figure Viewer's by its
/// window (`viewers`), and what is held elsewhere (`made`, asked only for a section told). The nearer it is asked, the
/// more it tells: of everything a line for each thing, of a section named all its rows say, of a thing named its row
/// whole, with the form its window draws (`zlc_core::rows`). All of it at once is more than a client's model is shown of one reply.
pub fn get_state(params: &Value, live: &Value, viewers: &[(String, &Value)], made: impl Fn(StateSection) -> Option<Value>) -> Result<Value, String> {
    let asked: GetState = serde_json::from_value(params.clone()).map_err(|error| error.to_string())?;
    let mut state = Map::new();
    let mut holding: Vec<(&str, Map<String, Value>)> = Vec::new();
    for (things, id) in [(&NODES, &asked.node), (&DEVICES, &asked.device), (&PANELS, &asked.panel)] {
        let Some(id) = id else { continue };
        let named = |document: &Value| things.rows(document).into_iter().find(|row| row[things.key] == id.as_str()).map(|row| (things.section.to_owned(), json!([row])));
        if let Some(told) = named(live) { state.extend([told]); continue; }
        let (window, told) = viewers.iter().find_map(|(window, document)| Some((window.as_str(), named(document)?))).ok_or_else(|| things.none(id))?;
        match holding.iter_mut().find(|(held, _)| *held == window) { Some((_, held)) => held.extend([told]), None => holding.push((window, Map::from_iter([told]))) }
    }
    let in_window = |window: &str, mut told: Map<String, Value>| { told.insert("window".into(), json!(window)); Value::Object(told) };
    if !holding.is_empty() { state.insert("viewers".into(), Value::Array(holding.into_iter().map(|(window, told)| in_window(window, told)).collect())); }
    let sections = match &asked.sections { Some(sections) => &sections[..], None if state.is_empty() => &StateSection::ALL, None => &[] };
    for section in sections {
        let key = section.key();
        // The rows named are what is asked of their section.
        if state.contains_key(&key) { continue; }
        let lines = asked.sections.is_none();
        let told = match section {
            // What could be added to a Figure is not told of it, nor its record (`read_file` reads that of the archive).
            StateSection::Viewers => Value::Array(viewers.iter().map(|(window, document)| in_window(window, ["document", "panels", "logic"].into_iter()
                .map(|key| (key.to_owned(), facts(key, document, lines))).collect())).collect()),
            section => made(*section).unwrap_or_else(|| facts(&key, live, lines)),
        };
        // Nothing to say (no Stop all was asked): said only to who asks for it.
        if asked.sections.is_some() || !told.is_null() { state.insert(key, told); }
    }
    Ok(Value::Object(state))
}

/// What a section of `document` says: of things, each in a line (`lines`) or all its row says but its form; of the board,
/// what is not one panel's; of a Figure's document, what is not its record.
fn facts(section: &str, document: &Value, lines: bool) -> Value {
    if let Some(things) = [&NODES, &DEVICES, &PANELS].into_iter().find(|things| things.section == section) {
        return things.rows(document).iter().map(|row| if lines { line(row, things.line) } else { rows::facts(row) }).collect();
    }
    let but = |left: &[&str]| document[section].as_object().map_or(Value::Null, |said| said.iter().filter(|(key, _)| !left.contains(&key.as_str())).map(|(key, value)| (key.clone(), value.clone())).collect());
    match section { "board" => but(&["panels", "frozen"]), "document" => but(&["info", "flow"]), _ => document[section].clone() }
}

fn pending(call: &RemoteCall) -> Pending {
    Pending { reply: call.reply.clone(), panel: call.params["panel"].as_str().map(str::to_owned), opens: call.name == "open",
        // get_fit answers with the fit table itself (v2 lab_results), as workbench commands answer with their result.
        workbench: zlc_workbench::Workbench::handles(&call.name) || call.name.starts_with("pulse_") || call.name == "get_fit",
        save: call.name == "save", viewer: None, jobs: 0, answer: None, change: None, note: None }
}

/// Answer the remote command a state message answers: its reply (reply.rs) and the state it carries. Its first answer
/// is its own; only a failure takes the place of that.
pub fn settle(accepted: &Value, asked: &mut Asked) {
    let Some(request) = accepted["request"].as_u64() else { return };
    let Some(entry) = asked.waiting.get_mut(&request) else { return };
    let mut answer = answer(entry, accepted);
    if let (Ok(ToolOutput { json: Value::Object(said), .. }), Some(note)) = (&mut answer, &entry.note) { said.insert("note".into(), json!(note)); }
    let change = entry.change.take();
    if answer.is_err() { asked.refused.insert(request); } else if change.is_some() { asked.changed = change; }
    if answer.is_err() || entry.answer.is_none() { entry.answer = Some(answer); }
    asked.give(request);
}

/// What a state message says to who asked the command it answers.
fn answer(entry: &Pending, accepted: &Value) -> Result<ToolOutput, String> {
    if let Some(error) = accepted["error"].as_str() { return Err(error.to_owned()); }
    // A save onto files already there wrote nothing (the window asks Overwrite or Cancel): refused, naming them.
    if let Some(existing) = accepted["saved"]["exists"].as_array().filter(|_| entry.save) {
        let files: Vec<&str> = existing.iter().filter_map(Value::as_str).collect();
        let one = files.len() == 1;
        return Err(format!("Nothing was saved: {} already exist{}. Pass overwrite: true to write over {}.",
                           files.join(" and "), if one { "s" } else { "" }, if one { "it" } else { "them" }));
    }
    // A command about a panel answers with the panel's row, any other with its result.
    if entry.workbench || !(entry.opens || entry.save || entry.panel.is_some()) { return Ok(ToolOutput { json: accepted["result"].clone(), png: None }); }
    // A Figure Viewer's document is told as its own section (viewer_message).
    let of = |row: &&Value| entry.opens || entry.panel.as_deref().is_some_and(|panel| row["id"] == panel);
    let mut reply = json!({"panels": panels(accepted.get("viewer").unwrap_or(accepted)).iter().filter(of).map(rows::facts).collect::<Value>()});
    if !accepted["result"].is_null() { reply["result"] = accepted["result"].clone(); }
    // A save answers with the files it wrote (the document's `saved`).
    if entry.save { reply["saved"] = accepted["saved"].clone(); }
    Ok(ToolOutput { json: reply, png: None })
}

/// A board: its nodes, and its state, which says what its panels show and publish. The live one, or that of the Figure
/// Viewer in `window`, whose nodes are there while a Figure is open in it.
pub struct Board<'a> { pub window: Option<String>, pub nodes: Option<&'a Workbench>, pub state: &'a Value }

/// What the boards know of what is to come.
pub fn known<'a>(boards: &[Board], rests: &'a Rests<'a>) -> Known<'a> {
    let nodes = || boards.iter().filter_map(|board| board.nodes);
    Known { begin: nodes().flat_map(Workbench::to_begin).collect(), come: nodes().flat_map(Workbench::to_come).collect(),
            made: boards.iter().flat_map(|board| made(board.state)).collect(), rests }
}

/// What the panels of a board publish of what they show, each with the signal that is.
fn made(board: &Value) -> Vec<(Arc<str>, Arc<str>)> {
    fn rows(rows: &Value) -> impl Iterator<Item = &Value> { rows.as_array().into_iter().flatten() }
    rows(&board["board"]["panels"]).flat_map(|row| {
        let shown = rows(&board["panels"]).find(|shown| shown["id"] == row["panel"]).and_then(|shown| shown["binding"]["signal"].as_str()).unwrap_or_default();
        rows(&row[rows::FORM]["outputs"]).filter(|output| output["published"] != false).filter_map(|output| Some((output["signal"].as_str()?.into(), shown.into())))
            .collect::<Vec<_>>()
    }).collect()
}

/// A client's wait: for more of a signal than it had as that was asked (its newest then), for a node's run to be as it is
/// waited for (on the board in the window named), or for both; or until its time is up.
pub struct Waiter { signal: Option<(String, Option<PublicationKey>)>, node: Option<(Option<String>, Due, RunMilestone)>, pub until: Instant, reply: Reply }

/// Whether the run is as `until` says; one that is stopping is not ready any more.
fn reached(run: &Value, until: RunMilestone) -> bool {
    match until {
        RunMilestone::Ready => run["ready"] == true && run["state"] == "running",
        RunMilestone::Request => run["request"].is_object(),
        RunMilestone::Completed => run["state"] == "completed",
    }
}

/// Whether that is said now: it is reached, it can be no more, or the run asks the operator (v2: a review releases the wait
/// so it can be answered).
fn settled(run: &Value, until: RunMilestone) -> bool {
    reached(run, until) || matches!(run["state"].as_str(), Some("completed" | "stopped" | "failed")) || run["request"].is_object()
}

/// The wait a call asks for: of a node, on the board that holds it; the one whose run is named, as its record says.
pub fn waiter(call: &RemoteCall, boards: &[Board], runtime: &Runtime) -> Result<Waiter, String> {
    let asked: Wait = serde_json::from_value(call.params.clone()).map_err(|error| error.to_string())?;
    let on = |whose: &dyn Fn(&Workbench) -> Option<String>| boards.iter().find_map(|board| Some((&board.window, board.nodes?, whose(board.nodes?)?)));
    let on = match (&asked.node, &asked.run) {
        (Some(node), _) => Some(on(&|nodes| nodes.has_node(node).then(|| node.clone())).ok_or_else(|| no_node(node))?),
        (None, Some(run)) => Some(on(&|nodes| nodes.node_of(run).map(str::to_owned)).ok_or_else(|| no_run(run))?),
        (None, None) if asked.signal.is_none() => return Err("wait needs a node, a run or a signal".into()),
        (None, None) => None,
    };
    // What is held up is owed all the same: who asks is told why it does not come.
    let known = known(boards, &|_| None);
    let node = on.map(|(window, nodes, node)| Ok::<_, String>((window.clone(), nodes.due(&node, asked.run.as_deref(), runtime, &known)?, asked.until.unwrap_or_default()))).transpose()?;
    let signal = asked.signal.map(|signal| there(&signal, boards, &known, runtime).then(|| runtime.newest(&signal)).ok_or_else(|| no_signal(&signal)).map(|newest| (signal, newest))).transpose()?;
    Ok(Waiter { signal, node, until: Instant::now() + asked.timeout_seconds.unwrap_or_default().0, reply: call.reply.clone() })
}

/// Whether there is such a signal: the Runtime has it, or a node or a panel is to publish it.
fn there(signal: &str, boards: &[Board], known: &Known, runtime: &Runtime) -> bool {
    known.made.iter().any(|(made, _)| **made == *signal) || boards.iter().any(|board| board.nodes.is_some_and(|nodes| nodes.publisher(signal).is_some()))
        || runtime.signals().iter().any(|held| &*held.signal == signal)
}

impl Waiter {
    /// Its answer, once there is one: all it waits for is there, or some of that comes no more (with why, and the run that
    /// ended without), what it is on is gone, or its time is up.
    fn answer(&self, boards: &[Board], known: &Known, runtime: &Runtime, now: Instant) -> Option<Result<Value, String>> {
        let (mut parts, mut report, mut note) = (Vec::new(), json!({"timed_out": false, "reached": false}), None);
        if let Some((window, due, until)) = &self.node {
            let Some(board) = boards.iter().find(|board| board.window == *window) else { return Some(Err(closed(window.as_deref().unwrap_or_default()))) };
            let Some(nodes) = board.nodes.filter(|nodes| nodes.has_node(&due.node)) else { return Some(Err(no_node(&due.node))) };
            parts.push(match nodes.came(due, runtime, known) {
                None => None,
                Some(Err(why)) => { note = Some(why); Some(false) }
                Some(Ok(run)) => { let run = run.row(); let said = settled(&run, *until).then(|| reached(&run, *until)); report["run"] = run; said }
            });
        }
        if let Some((signal, before)) = &self.signal {
            if !there(signal, boards, known, runtime) { return Some(Err(no_signal(signal))); }
            // Whether that was the last is looked at first: what is published in between is not missed.
            let (over, newest) = (known.over(runtime, signal), runtime.newest(signal));
            report["newest"] = json!(newest.as_ref().map(publication));
            parts.push(if newest.is_some() && newest != *before { Some(true) } else {
                over.map(|why| {
                    note = note.take().or(why);
                    let run = boards.iter().find_map(|board| board.nodes?.publisher(signal)?.1);
                    if let Some(run) = run.filter(|_| report.get("run").is_none()) { report["run"] = run.row(); }
                    false
                })
            });
        }
        let (reached, over) = (parts.iter().all(|part| *part == Some(true)), parts.contains(&Some(false)));
        if !reached && !over && now < self.until { return None; }
        (report["reached"], report["timed_out"]) = (json!(reached), json!(!reached && !over));
        if let Some(note) = note { report["note"] = json!(note); }
        Some(Ok(report))
    }
}

/// Answer the waits that have an answer.
pub fn check_waiters(boards: &[Board], known: &Known, runtime: &Runtime, waiters: &mut Vec<Waiter>, now: Instant) {
    waiters.retain(|waiter| {
        let Some(answer) = waiter.answer(boards, known, runtime, now) else { return true };
        let _ = waiter.reply.send(answer.map(|json| ToolOutput { json, png: None }));
        false
    });
}

/// Which publication of a signal it is, as read_signal names it.
pub fn publication(key: &PublicationKey) -> Value { json!({"generation": key.generation.as_uuid().to_string(), "revision": key.revision, "ordinal": key.ordinal}) }

/// What a signal's axes and its value are, wherever a client is told.
pub(crate) fn schema_json(schema: &DatasetSchema) -> Value {
    let domains = [("repeat", DomainRole::Repeat), ("point", DomainRole::Point), ("cell", DomainRole::Cell)];
    let mut result = serde_json::Map::new();
    for (name, role) in domains {
        result.insert(name.into(), Value::Array(schema.domain(role).axes().iter().map(|axis| json!({
            "id": axis.id(), "name": axis.name(), "role": axis.role(), "size": axis.len(), "unit": axis.unit()})).collect()));
    }
    result.insert("value".into(), json!({"unit": schema.value().unit(), "name": schema.value().name(),
                                          "dtype": format!("{:?}", schema.dtype()).to_lowercase()}));
    Value::Object(result)
}

/// `list_signals`: the signals there are, a line each, or the one named whole.
pub fn list_signals(runtime: &Runtime, params: &Value) -> Result<Value, String> {
    let asked: ListSignals = serde_json::from_value(params.clone()).map_err(|error| error.to_string())?;
    let whole = |source: &SignalDescription| json!({
        "signal": source.signal.as_ref(), "owner": source.generation.owner(), "shape": crate::panels::shape_text(&source.schema), "unit": source.schema.value().unit(),
        "published": source.published, "sealed": source.sealed, "finite": source.finite, "newest": runtime.newest(&source.signal).as_ref().map(publication),
        "history_capacity": source.history_capacity, "retained_events": source.retained_events, "schema": schema_json(&source.schema)});
    let held = runtime.signals();
    let told: Vec<Value> = match &asked.signal {
        None => held.iter().map(|source| line(&whole(source), &["/signal", "/shape", "/unit", "/published", "/sealed"])).collect(),
        Some(named) => vec![held.iter().find(|source| &*source.signal == named).map(whole).ok_or_else(|| no_signal(named))?],
    };
    Ok(json!({"signals": told}))
}

/// `list_runs`: the runs of every workbench, the newest first, a line each.
pub fn list_runs<'a>(workbenches: impl Iterator<Item = &'a Workbench>, params: &Value) -> Result<Value, String> {
    let asked: ListRuns = serde_json::from_value(params.clone()).map_err(|error| error.to_string())?;
    let (mut runs, mut there) = (Vec::new(), false);
    for workbench in workbenches {
        there |= asked.node.as_deref().is_none_or(|node| workbench.has_node(node));
        runs.extend(workbench.list_runs(asked.node.as_deref()));
    }
    // One taken away has its runs still.
    if let Some(node) = asked.node.as_deref().filter(|_| !there && runs.is_empty()) { return Err(no_node(node)); }
    runs.sort_by(|one, other| other["started_at"].as_str().cmp(&one["started_at"].as_str()));
    runs.truncate(asked.limit.map_or(usize::MAX, |limit| limit as usize));
    Ok(json!({"runs": runs.iter().map(|run| line(run, &["/run", "/state", "/started_at", "/ended_at", "/error"])).collect::<Vec<_>>()}))
}

/// `get_run`: the run named, whole, of whichever workbench.
pub fn get_run<'a>(mut workbenches: impl Iterator<Item = &'a Workbench>, params: &Value) -> Result<Value, String> {
    let asked: RunRef = serde_json::from_value(params.clone()).map_err(|error| error.to_string())?;
    workbenches.find_map(|workbench| workbench.get_run(&asked.run)).ok_or_else(|| no_run(&asked.run))
}

fn no_signal(named: &str) -> String { format!("No signal {named:?} (list_signals names the signals)") }
fn no_node(named: &str) -> String { NODES.none(named) }
fn no_run(named: &str) -> String { format!("No run {named:?} in this session (list_runs names them)") }
pub fn no_panel(named: &str) -> String { PANELS.none(named) }

pub use zlc_plot::host::png;

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use zlc_core::dataset::{DataBlock, Validity};
    use zlc_core::runtime::{Bundle, Declaration, Generation, Input, Storage};
    use zlc_core::schema::{Axis, Coordinates, Domain, ValidityContract, ValueSchema};
    use zlc_core::{DType, OwnedBuffer};

    fn answer(save: bool, accepted: &Value) -> Result<Value, String> {
        let (reply, answers) = mpsc::channel();
        let mut asked = Asked::default();
        asked.ask(7, &call(if save { "save" } else { "describe" }, json!({}), reply), None);
        settle(accepted, &mut asked);
        answers.recv().unwrap().map(|output| output.json)
    }

    fn call(name: &str, params: Value, reply: Reply) -> RemoteCall { RemoteCall { origin: Origin::Remote("ai".into()), name: name.into(), params, reply } }

    /// A state of a node, a device and a board, with a Figure open beside it, each row with its form.
    fn held() -> (Value, Value) {
        let form = json!({"controls": [{"name": "x"}]});
        (json!({"type": "state", "saved": null, "document": {"path": "", "title": "Live sources"}, "workspace": {"root": "C:\\lab"}, "apparatus": {"dirty": false},
            "devices": [{"instance_id": "rf", "state": "open", "pending": null, "unopened_ports": [], "fields": [{"name": "power", "current": -3.0, "form": {"units": ["dBm"]}}], "form": form}],
            "logic": [{"node_id": "camera", "state": "running", "values": {"repeat": 0}, "run": {"run": "camera#1", "state": "running", "error": null}, "form": form},
                {"node_id": "occupancy", "state": "draft", "values": {}, "run": null, "form": form}],
            "board": {"panels": [{"panel": "panel-2", "title": "Traps", "name": "Traps", "interval_ms": 100, "form": {"signal_tree": []}},
                {"panel": "panel-1", "title": null, "name": "camera/frames", "interval_ms": 50, "form": {"signal_tree": []}}], "paused": false, "frozen": {"panel-2": "The scan runs"}},
            "panels": [{"id": "panel-1", "title": "panel-1", "kind": "image", "binding": {"signal": "@logic/camera/frames", "window": 1}, "error": null, "form": form},
                {"id": "panel-2", "title": "panel-2", "kind": "curve", "binding": {"signal": "", "window": 1}, "error": "No data", "form": form}, {"id": "edit-1", "kind": "curve", "form": form}],
            "signals": [], "diagnostics": {"mib": 64}, "node_types": [1], "device_types": [1], "plot_kinds": [1]}),
         json!({"type": "state", "document": {"path": "a.npz", "info": {"tabs": [1]}, "flow": {"rows": [1]}}, "signals": [], "data": [], "plot_kinds": [1], "processor_types": [1],
            "record_unsent": true, "panels": [{"id": "figure-1-1", "kind": "curve", "size": "2x2", "form": form}],
            "board": {"panels": [{"panel": "figure-1-1", "name": "data", "form": {"signal_tree": []}}], "paused": false}}))
    }

    fn read(params: Value) -> Result<Value, String> {
        let (live, figure) = held();
        get_state(&params, &live, &[("figure-viewer-1".into(), &figure)], |section| (section == StateSection::Pulse).then(|| json!({"running": true})))
    }

    /// Nothing named: a line for each thing, what it is and how it stands, a panel's name and picture in one; and not the
    /// lists of what could be added.
    #[test]
    fn a_state_read_says_of_everything_a_line() {
        let state = read(json!({})).unwrap();
        assert_eq!(state.as_object().unwrap().keys().collect::<Vec<_>>(), ["workspace", "apparatus", "devices", "logic", "board", "panels",
            "pulse", "viewers", "diagnostics"], "and nothing of what has nothing to say (no Stop all was asked)");
        assert_eq!(state["devices"], json!([{"instance_id": "rf", "state": "open"}]));
        assert_eq!(state["logic"], json!([{"node_id": "camera", "state": "running", "run": {"run": "camera#1", "state": "running"}}, {"node_id": "occupancy", "state": "draft"}]));
        assert_eq!(state["panels"], json!([{"id": "panel-2", "name": "Traps", "kind": "curve", "frozen": "The scan runs", "error": "No data"},
            {"id": "panel-1", "name": "camera/frames", "kind": "image", "binding": {"signal": "@logic/camera/frames"}}, {"id": "edit-1", "kind": "curve"}]), "in the board's order");
        assert_eq!(state["board"], json!({"paused": false}));
        assert_eq!(state["viewers"], json!([{"document": {"path": "a.npz"}, "panels": [{"id": "figure-1-1", "name": "data", "kind": "curve"}], "logic": [],
            "window": "figure-viewer-1"}]), "a Figure's record is its file's");
    }

    /// Of a section named, all its rows say but their forms.
    #[test]
    fn a_section_named_is_told_with_all_its_rows_say() {
        let state = read(json!({"sections": ["devices", "panels", "viewers"]})).unwrap();
        assert!(!state.to_string().contains("form"), "{state}");
        assert_eq!(state["devices"], json!([{"instance_id": "rf", "state": "open", "pending": null, "unopened_ports": [], "fields": [{"name": "power", "current": -3.0}]}]));
        assert_eq!(state["panels"][1], json!({"id": "panel-1", "title": null, "name": "camera/frames", "interval_ms": 50, "kind": "image",
            "binding": {"signal": "@logic/camera/frames", "window": 1}, "error": null}));
        assert_eq!(state["viewers"][0]["panels"], json!([{"id": "figure-1-1", "name": "data", "kind": "curve", "size": "2x2"}]));
        // What has nothing to say is told when asked for.
        assert_eq!(read(json!({"sections": ["stop_all", "pulse"]})).unwrap(), json!({"stop_all": null, "pulse": {"running": true}}));
        // The sections are one list, the tool's schema's: another name is refused, saying which there are.
        let refused = read(json!({"sections": ["viewer"]})).unwrap_err();
        assert!(refused.contains("viewer") && refused.contains("`viewers`") && refused.contains("`logic`"), "{refused}");
    }

    /// A row named is told whole, its form with it, and alone unless sections are named beside it.
    #[test]
    fn a_row_named_is_told_with_its_form() {
        let (live, _) = held();
        assert_eq!(read(json!({"node": "camera"})).unwrap(), json!({"logic": [live["logic"][0]]}));
        // Not where the axes of its picture stand, which is as long as its grid has cells.
        assert_eq!(panels(&json!({"panels": [{"id": "edit", "form": {"axes": [{"role": "image"}], "models": []}}]})), [json!({"id": "edit", "form": {"models": []}})]);
        assert_eq!(read(json!({"device": "rf"})).unwrap(), json!({"devices": [live["devices"][0]]}));
        assert_eq!(read(json!({"panel": "panel-2"})).unwrap(), json!({"panels": [{"id": "panel-2", "title": "Traps", "name": "Traps", "interval_ms": 100, "kind": "curve",
            "binding": {"signal": "", "window": 1}, "error": "No data", "frozen": "The scan runs", "form": {"signal_tree": [], "controls": [{"name": "x"}]}}]}));
        assert_eq!(read(json!({"panel": "figure-1-1"})).unwrap(), json!({"viewers": [{"panels": [{"id": "figure-1-1", "name": "data", "kind": "curve", "size": "2x2",
            "form": {"signal_tree": [], "controls": [{"name": "x"}]}}], "window": "figure-viewer-1"}]}));
        // Beside it, the sections named: another's rows without their forms, its own section the row alone.
        let state = read(json!({"node": "camera", "sections": ["logic", "devices"]})).unwrap();
        assert_eq!((&state["logic"], state["devices"][0].get("form")), (&json!([live["logic"][0]]), None));
        for (params, refused) in [(json!({"node": "gone"}), "No logic node \"gone\" (get_state names the logic nodes)"),
            (json!({"device": "gone"}), "No device \"gone\" (get_state names the devices)"), (json!({"panel": "panel-9"}), "No panel \"panel-9\" (get_state names the panels)")] {
            assert_eq!(read(params).unwrap_err(), refused);
        }
    }

    /// What a client leaves out of a panel's settings, or gives as null, is put in for the plot, which takes them whole; a
    /// selector goes on from the panel's own, in whichever window that is.
    #[test]
    fn a_panels_settings_are_taken_whole() {
        let states = [json!({"panels": []}), json!({"panels": [{"id": "figure-1-2", "target": {"selectors": [{"kind": "area", "revision": 3}]}}]})];
        let area = json!({"x": [1, 2], "y": [3, 4]});
        let given = json!({"panel": "figure-1-2", "size": null, "binding": null, "fit": {"model": "gaussian_offset", "options": null}, "viewport": {"x": [1, 2]}, "facet_focus": null,
            "selectors": [{"kind": "area", "value": area}, {"kind": "threshold", "value": 5}]});
        let told = command_for(&call("configure", given, mpsc::channel().0), 7, row(states.iter(), "figure-1-2"), Path::new("")).unwrap();
        assert_eq!(parameters(&told), json!({"panel": "figure-1-2", "fit": {"model": "gaussian_offset"}, "viewport": {"x": [1, 2], "y": null}, "facet_focus": null,
            "selectors": [{"kind": "area", "value": area, "facet_index": null, "revision": 4}, {"kind": "threshold", "value": 5, "facet_index": null, "revision": 1}]}));
    }

    /// A call that names what nobody has is refused before anything is done, as a read of it is.
    #[test]
    fn a_call_names_what_is_there() {
        let named = |params: Value| named(&params, &|panel| panel == "panel-1", &|node| node == "camera", &|device| device == "rf");
        assert_eq!(named(json!({"panel": "panel-1", "node": "camera", "device": "rf", "order": ["panel-1"]})), Ok(()));
        // An order of pairs is a pulse's, and what is no name of these is judged by whoever it is for.
        assert_eq!(named(json!({"order": [["a", "b"]], "panel": null, "node_id": "gone", "signal": "gone"})), Ok(()));
        for (params, refused) in [(json!({"panel": "gone"}), no_panel("gone")), (json!({"order": ["panel-1", "gone"]}), no_panel("gone")), (json!({"node": ""}), no_node("")),
            (json!({"node": "camera", "device": "gone"}), DEVICES.none("gone"))] { assert_eq!(named(params), Err(refused)); }
    }

    /// The live board, of no nodes, in this state.
    fn board(state: &Value) -> Board<'_> { Board { window: None, nodes: None, state } }
    fn ask(params: Value, boards: &[Board], runtime: &Runtime) -> (Result<Waiter, String>, mpsc::Receiver<Result<ToolOutput, String>>) {
        let (reply, answers) = mpsc::channel();
        (waiter(&call("wait", params, reply), boards, runtime), answers)
    }
    /// Look at the waits, `come` being what the nodes are still to publish.
    fn look(state: &Value, come: &[&str], runtime: &Runtime, waiters: &mut Vec<Waiter>, now: Instant, rests: &Rests) {
        let boards = [board(state)];
        check_waiters(&boards, &Known { come: come.iter().map(|signal| (*signal).into()).collect(), ..known(&boards, rests) }, runtime, waiters, now);
    }

    /// A run is waited for until it is as was asked, can be no more, or asks the operator; one that is stopping is ready no
    /// more, and one that failed has not completed.
    #[test]
    fn a_run_answers_a_wait_as_it_is() {
        use RunMilestone::{Completed, Ready, Request};
        let as_it_is = |run: Value| [Ready, Request, Completed].map(|until| settled(&run, until).then(|| reached(&run, until)));
        let (yes, no) = (Some(true), Some(false));
        for (run, told) in [(json!({"state": "starting", "ready": false, "request": null}), [None; 3]), (json!({"state": "running", "ready": true, "request": null}), [yes, None, None]),
            (json!({"state": "running", "ready": false, "request": {"kind": "review"}}), [no, yes, no]), (json!({"state": "stopping", "ready": true, "request": null}), [None; 3]),
            (json!({"state": "stopped", "ready": true, "request": null}), [no; 3]), (json!({"state": "failed", "ready": false, "request": null}), [no; 3]),
            (json!({"state": "completed", "ready": true, "request": null}), [no, no, yes])] { assert_eq!(as_it_is(run.clone()), told, "{run}"); }
        // What no board has is refused, as get_state refuses it; nor is there a wait for nothing.
        for (params, refused) in [(json!({"node": "gone"}), &*no_node("gone")), (json!({}), "wait needs a node, a run or a signal"), (json!({"run": "camera#1"}), &*no_run("camera#1"))] {
            assert_eq!(ask(params, &[board(&json!({}))], &Runtime::new()).0.err().unwrap(), refused);
        }
    }

    /// What a client still asked of a Figure Viewer is answered when its window closes, and what it asked of its nodes when
    /// they go with the Figure they read.
    #[test]
    fn a_figure_viewer_that_goes_answers_what_was_asked_of_it() {
        let mut asked = Asked::default();
        let mut ask = |request: u64, name: &str, viewer: Option<u32>| {
            let (reply, answers) = mpsc::channel();
            asked.ask(request, &call(name, json!({}), reply), None);
            if let Some(number) = viewer { in_viewer(&mut asked, &json!({"id": request}), number); }
            answers
        };
        let (node, panel, other, board) = (ask(1, "start_node", Some(1)), ask(2, "configure", Some(1)), ask(3, "start_node", Some(2)), ask(4, "start_node", None));
        viewer_gone(&mut asked, 1, true);
        assert_eq!(node.try_recv().unwrap().unwrap_err(), "Another Figure was opened in the window figure-viewer-1");
        assert!(panel.try_recv().is_err());
        viewer_gone(&mut asked, 1, false);
        assert_eq!(panel.try_recv().unwrap().unwrap_err(), "The window figure-viewer-1 was closed");
        assert!(other.try_recv().is_err() && board.try_recv().is_err() && asked.waiting.len() == 2);
    }

    /// What a layout or a recipe loads is on the board before it is drawn: the list of panels has it.
    #[test]
    fn a_panel_just_loaded_is_there_before_it_is_drawn() {
        let (mut live, _) = held();
        live["board"]["panels"].as_array_mut().unwrap().push(json!({"panel": "panel-3", "name": "Loaded", "interval_ms": 100, "form": {"signal_tree": []}}));
        assert_eq!(get_state(&json!({}), &live, &[], |_| None).unwrap()["panels"][2], json!({"id": "panel-3", "name": "Loaded"}));
    }

    /// A panel is read once it shows all there was when it was asked, and no later shot. What it cannot show, or will not
    /// while nothing is drawn, is refused saying why; and never is what it showed of another signal given for its own.
    #[test]
    fn a_panel_is_read_with_all_the_data_there_was_when_it_was_asked() {
        use Turn::{Later, Never, Now};
        const FRAMES: &str = "@logic/camera/frames";
        let (runtime, schema) = (Runtime::new(), scalar());
        let begin = |signal: &str| runtime.begin(signal, vec![Declaration { signal: signal.into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        let run = begin(FRAMES);
        let shot = |ordinal: u64| { commit(&runtime, &run, FRAMES, &schema, ordinal); (seen(&runtime, FRAMES), runtime.moment(FRAMES)) };
        let turn = |shows: Option<&Seen>, given: Option<&Seen>, error: Option<&str>, then: &Moment, still: Option<&str>|
            Shown { panel: "panel-1", signal: FRAMES, shows, given, error, says: Some("Waiting for data") }.read(&runtime, then, &|_| still.map(str::to_owned));
        assert!(matches!(turn(None, None, None, &runtime.moment(FRAMES), None),
            Later(why) if why == "A run that is to publish @logic/camera/frames was started and has published nothing of it yet (wait {signal} ends once there is more)"), "its first is owed");
        let ((first, one), (second, two)) = (shot(0), shot(1));
        assert_eq!(turn(Some(&first), Some(&first), None, &one, None), Now, "the second came after it was asked");
        assert!(matches!(turn(Some(&first), Some(&first), None, &two, None), Later(why) if why == "panel-1 does not show yet what there was of @logic/camera/frames when it was asked"));
        assert_eq!(turn(Some(&second), Some(&second), Some("Overlay: gone"), &two, Some("the board is paused")), Now, "it shows it, whatever else is wrong");
        assert_eq!(turn(Some(&first), Some(&second), Some("Too many points"), &two, None), Never("panel-1 cannot show the newest of @logic/camera/frames: Too many points".into()));
        assert!(matches!(turn(Some(&first), Some(&first), Some("Too many points"), &two, None), Later(_)), "that was of the first: the second may do");
        assert_eq!(turn(Some(&first), Some(&first), None, &two, Some("the board is paused")), Never("panel-1 does not show the newest of @logic/camera/frames: the board is paused".into()));
        // Given another signal: the picture it still shows is not of that.
        let other = begin("@logic/other/frames");
        commit(&runtime, &other, "@logic/other/frames", &schema, 0);
        let shown = |signal: &str| Shown { panel: "panel-1", signal, shows: Some(&second), given: Some(&second), error: None, says: Some("Waiting for data") }.read(&runtime, &runtime.moment(signal), &|_| None);
        assert!(matches!(shown("@logic/other/frames"), Later(_)));
        assert_eq!(shown("@logic/third/frames"), Never("panel-1 shows nothing of @logic/third/frames yet: Waiting for data".into()));
        // Asked after its node was started: what it shows is of the run before, until that one has published or is over.
        runtime.seal(&run, json!({})).unwrap();
        let started = runtime.starting([FRAMES.into()]);
        let then = runtime.moment(FRAMES);
        let shows = |then: &Moment| turn(Some(&second), Some(&second), None, then, None);
        assert_eq!(shows(&two), Now, "started after that was asked");
        assert!(matches!(shows(&then), Later(why) if why == format!("A run that is to publish @logic/camera/frames was started and has published nothing of it yet (wait {{signal}} ends once there is more). \
            What there is of @logic/camera/frames until then: read_signal {{signal, generation: \"{}\"}}", run.id().as_uuid())));
        assert_eq!(stale(&runtime, FRAMES), None);
        drop(started);
        assert_eq!(shows(&then), Now);
        assert_eq!(stale(&runtime, FRAMES).as_deref(), Some("The run started last of what publishes @logic/camera/frames has published nothing of it: this was made before."));
        let next = begin(FRAMES);
        commit(&runtime, &next, FRAMES, &schema, 0);
        assert!(matches!(shows(&then), Later(_)));
        assert_eq!(stale(&runtime, FRAMES), None);
        // What a processor at rest made of that run stays of it.
        const LEVEL: &str = "@logic/derive/level";
        let made = runtime.begin_consuming("derive", vec![Declaration { signal: LEVEL.into(), schema: schema.clone(), storage: Storage::Latest }], json!({}), FRAMES.into(), Some(next.id()), None).unwrap();
        commit(&runtime, &made, LEVEL, &schema, 0);
        for run in [&made, &next] { runtime.seal(run, json!({})).unwrap(); }
        assert_eq!(stale(&runtime, LEVEL), None);
        begin(FRAMES);
        assert_eq!(stale(&runtime, LEVEL).as_deref(), Some("@logic/derive/level was made of an earlier run of @logic/camera/frames than the last: start derive to make it anew."));
        runtime.withdraw(FRAMES).unwrap();
        assert_eq!(stale(&runtime, LEVEL).as_deref(), Some("There is nothing now of @logic/camera/frames to make @logic/derive/level anew of: this was made before."));
    }

    /// A signal is read once there is all of it there was when it was asked, held as it then is; of a run that is named,
    /// at once. What a panel makes as it draws is not waited for while that draws nothing, by a read or a wait, nor is what
    /// is made of it.
    #[test]
    fn a_signal_is_read_with_all_there_was_when_it_was_asked() {
        use Turn::{Later, Never};
        const FRAMES: &str = "@logic/camera/frames";
        const CENTER: &str = "@logic/panel-1/center";
        let (runtime, schema, root) = (Runtime::new(), scalar(), PathBuf::from("."));
        let paused = std::cell::Cell::new(false);
        let rests = |panel: &str| (paused.get() && panel == "panel-1").then(|| "the board is paused".to_owned());
        let read = |signal: &str, then: &Moment| taken(&runtime, &json!({"signal": signal}), then, &rests, &|_| None).map(|taken| taken.told(&root).unwrap().json);
        let expose = |shots: u64| {
            let run = runtime.begin("camera", vec![Declaration { signal: FRAMES.into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
            for ordinal in 0..shots { commit(&runtime, &run, FRAMES, &schema, ordinal); }
            run
        };
        // Its panel's drawing makes a fit of what it shows.
        let draw = |camera: &Generation| {
            let shown = runtime.read_latest(camera, FRAMES).unwrap();
            let fit = runtime.begin_derived("panel-1/fit", vec![Declaration { signal: CENTER.into(), schema: schema.clone(), storage: Storage::Latest }], json!({}), shown.key(), None).unwrap();
            let data = DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![1.0_f64]).into(), Validity::Uniform(true), None).unwrap();
            runtime.commit(&fit, &Bundle { inputs: vec![Input::Event { signal: CENTER.into(), ordinal: 0, data, origin: None, shot_time: None }], metadata: json!({}), parents: vec![shown] }).unwrap();
        };
        assert_eq!(read(FRAMES, &Moment::default()).err(), Some(Never("@logic/camera/frames has not published (list_signals names the signals)".into())));
        assert_eq!(taken(&runtime, &json!({"signal": FRAMES}), &Moment::default(), &rests, &|signal| (signal == FRAMES).then(|| "the camera is unplugged".into())).err(),
                   Some(Never("@logic/camera/frames has not published: the camera is unplugged".into())));
        let camera = expose(1);
        draw(&camera);
        let (before, live) = (runtime.moment(CENTER), json!({"panels": [{"id": "panel-1", "binding": {"signal": FRAMES}}],
            "board": {"panels": [{"panel": "panel-1", "form": {"outputs": [{"signal": CENTER, "published": true}]}}]}}));
        assert_eq!(read(CENTER, &before).unwrap()["ordinal"], 0);
        // The next run: what stands of the fit is of the one before.
        runtime.seal(&camera, json!({})).unwrap();
        let camera = expose(2);
        let then = runtime.moment(CENTER);
        assert_eq!(read(FRAMES, &runtime.moment(FRAMES)).unwrap()["ordinal"], 1);
        let held = runtime.newest(CENTER).unwrap().generation.as_uuid().to_string();
        let stands = format!(". What there is of {CENTER} until then: read_signal {{signal, generation: \"{held}\"}}");
        assert_eq!(read(CENTER, &then).err(), Some(Later(format!("{CENTER} is still being made of the newest of {FRAMES} (wait {{signal}} ends once there is more){stands}"))));
        assert!(read(CENTER, &before).is_ok(), "started after that was asked");
        let wait = || { let (wait, answer) = ask(json!({"signal": CENTER}), &[board(&live)], &runtime); (vec![wait.unwrap()], answer) };
        let (mut waits, answer) = wait();
        look(&live, &[FRAMES], &runtime, &mut waits, Instant::now(), &rests);
        assert!(answer.try_recv().is_err(), "it is drawn");
        paused.set(true);
        let why = format!("{CENTER} is made as panel-1 draws: the board is paused");
        assert_eq!(read(CENTER, &then).err(), Some(Never(why.clone() + &stands)));
        look(&live, &[FRAMES], &runtime, &mut waits, Instant::now(), &rests);
        assert_eq!(answer.try_recv().unwrap().unwrap().json, json!({"timed_out": false, "reached": false, "note": why, "newest": publication(&runtime.newest(CENTER).unwrap())}));
        assert_eq!(taken(&runtime, &json!({"signal": CENTER, "generation": held}), &then, &rests, &|_| None).ok().unwrap().told(&root).unwrap().json["generation"], json!(held));
        paused.set(false);
        draw(&camera);
        assert!(read(CENTER, &then).is_ok());
    }

    /// A file is named from the workspace's root; a pulse or a layout named by itself is in the folder of its kind.
    #[test]
    fn a_pulse_named_without_a_folder_is_in_its_own() {
        let root = Path::new("C:/lab/workspace");
        for (command, field, named, meant) in [("pulse_run", "document", "mot.json", "C:/lab/workspace/pulses/mot.json"), ("pulse_run", "document", "pulses/mot.json", "C:/lab/workspace/pulses/mot.json"),
            ("pulse_save", "path", "mot.json", "C:/lab/workspace/pulses/mot.json"), ("load_layout", "path", "day.json", "C:/lab/workspace/layouts/day.json"), ("read_layout", "path", "day.json", "C:/lab/workspace/layouts/day.json"),
            ("read_signal", "path", "all.npz", "C:/lab/workspace/all.npz"), ("pulse_open", "path", "D:/pulses/mot.json", "D:/pulses/mot.json")] {
            let mut params = json!({field: named});
            workspace_paths(command, &mut params, root);
            assert_eq!(Path::new(params[field].as_str().unwrap()), Path::new(meant), "{command} {named}");
        }
    }

    /// The newest of a signal, as who has it has seen it.
    fn seen(runtime: &Runtime, signal: &str) -> Seen {
        let run = runtime.signals().into_iter().find(|held| &*held.signal == signal).unwrap().generation;
        runtime.read_latest(&run, signal).unwrap().seen()
    }

    /// A command is answered once all that its jobs make is made -- a Figure opened takes two -- by its first answer; that
    /// it was refused, at once; and what of it could not be made, instead.
    #[test]
    fn a_command_is_answered_once_all_it_makes_is_made() {
        let mut asked = Asked::default();
        let ask = |asked: &mut Asked, request: u64, name: &str, jobs: u32| {
            let (reply, answers) = mpsc::channel();
            asked.ask(request, &call(name, json!({"panel": "panel-1"}), reply), (name == "configure").then(|| "of the run before".into()));
            for _ in 0..jobs { works(asked, &json!({"id": request})); }
            answers
        };
        let row = json!({"panels": [{"id": "panel-1"}]});
        let done = |request: u64, result: Value| json!({"request": request, "panels": row["panels"], "result": result});
        let (moved, opened, published, refused, half) = (ask(&mut asked, 1, "configure", 1), ask(&mut asked, 2, "open", 1), ask(&mut asked, 3, "publish_panel_outputs", 1),
            ask(&mut asked, 4, "configure", 1), ask(&mut asked, 5, "configure", 1));
        settle(&done(1, Value::Null), &mut asked);
        assert!(moved.try_recv().is_err(), "its region's values are still to come");
        asked.made(1, None);
        assert_eq!(moved.try_recv().unwrap().unwrap().json, json!({"panels": row["panels"], "note": "of the run before"}), "and what is to be said beside it");
        // Read, then drawn: what the second makes is waited for too.
        works(&mut asked, &json!({"id": 2}));
        asked.made(2, None);
        settle(&done(2, Value::Null), &mut asked);
        assert!(opened.try_recv().is_err());
        asked.made(2, None);
        assert!(opened.try_recv().unwrap().is_ok());
        // The workbench's own result, not what the worker then says of its job.
        settle(&done(3, json!({"published_outputs": {}})), &mut asked);
        settle(&done(3, Value::Null), &mut asked);
        asked.made(3, None);
        assert_eq!(published.try_recv().unwrap().unwrap().json, json!({"published_outputs": {}}));
        settle(&json!({"request": 4, "error": "No such field"}), &mut asked);
        assert_eq!(refused.try_recv().unwrap().unwrap_err(), "No such field");
        settle(&done(5, Value::Null), &mut asked);
        asked.made(5, Some("panel-1/roi: ValueError: no pixels".into()));
        assert_eq!(half.try_recv().unwrap().unwrap_err(), "The panel is as asked, but not all it makes is there: panel-1/roi: ValueError: no pixels");
        assert_eq!((asked.waiting.len(), asked.refused.iter().copied().collect::<Vec<_>>()), (0, vec![4]), "the last changed its panel");
    }

    /// What a client last changed is what was done last: what is still under way, or was refused after a while, is not.
    #[test]
    fn what_a_client_last_changed_is_what_has_been_done() {
        let (mut asked, (reply, _answers)) = (Asked::default(), mpsc::channel());
        for (request, name) in [(1, "start_node"), (2, "set_board"), (3, "open")] {
            asked.ask(request, &call(name, json!({}), reply.clone()), None);
            changes(&mut asked, &json!({"id": request}), json!(name));
        }
        assert_eq!(asked.changed.take(), None);
        settle(&json!({"request": 2, "result": null}), &mut asked);
        assert_eq!(asked.changed.take(), Some(json!("set_board")));
        settle(&json!({"request": 3, "error": "No such file"}), &mut asked);
        assert_eq!(asked.changed.take(), None);
        settle(&json!({"request": 1, "result": {"run": "camera#1"}}), &mut asked);
        assert_eq!(asked.changed.take(), Some(json!("start_node")), "asked first, done last");
    }

    /// A wait for data is for what comes after it was asked: neither what the signal has, nor that a run is still to
    /// start, answers it. It ends when nothing more comes, its run being over, and when its time is up.
    #[test]
    fn a_wait_for_data_is_for_data_to_come() {
        const FRAMES: &str = "@logic/camera/frames";
        let (runtime, schema, state) = (Runtime::new(), scalar(), json!({}));
        let begin = || runtime.begin("camera", vec![Declaration { signal: FRAMES.into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        let shot = |run: &Generation, ordinal: u64| commit(&runtime, run, FRAMES, &schema, ordinal);
        let mut waiters = Vec::new();
        let wait = |waiters: &mut Vec<Waiter>, params: Value| { let (wait, answer) = ask(params, &[board(&state)], &runtime); waiters.push(wait.unwrap()); answer };
        let look = |come: &[&str], waiters: &mut Vec<Waiter>, now: Instant| look(&state, come, &runtime, waiters, now, &|_| None);
        let run = begin();
        let first = wait(&mut waiters, json!({"signal": FRAMES}));
        look(&[FRAMES], &mut waiters, Instant::now());
        assert!(first.try_recv().is_err(), "it has published nothing");
        shot(&run, 0);
        look(&[FRAMES], &mut waiters, Instant::now());
        let answer = first.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["newest"]["ordinal"], answer.get("run")), (&json!(true), &json!(0), None));
        // It has data now; the run ends without more, which is said once its node knows how it ended.
        let more = wait(&mut waiters, json!({"signal": FRAMES}));
        runtime.seal(&run, json!({})).unwrap();
        look(&[FRAMES], &mut waiters, Instant::now());
        assert!(more.try_recv().is_err());
        look(&[], &mut waiters, Instant::now());
        let answer = more.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["timed_out"], &answer["newest"]["ordinal"]), (&json!(false), &json!(false), &json!(0)));
        // Started again: the ended run's data, still shown, are not what comes.
        let (again, short) = (wait(&mut waiters, json!({"signal": FRAMES})), wait(&mut waiters, json!({"signal": FRAMES, "timeout_seconds": 0.5})));
        look(&[FRAMES], &mut waiters, Instant::now());
        let next = begin();
        look(&[FRAMES], &mut waiters, Instant::now());
        assert!(again.try_recv().is_err() && short.try_recv().is_err(), "a run just begun has no data");
        look(&[FRAMES], &mut waiters, Instant::now() + Duration::from_secs(1));
        assert_eq!((short.try_recv().unwrap().unwrap().json, again.try_recv().is_err()), (json!({"timed_out": true, "reached": false, "newest": null}), true));
        shot(&next, 0);
        look(&[FRAMES], &mut waiters, Instant::now());
        assert_eq!(again.try_recv().unwrap().unwrap().json["reached"], true);
        assert!(ask(json!({"signal": "@logic/gone/frames"}), &[board(&state)], &runtime).0.err().unwrap().contains("list_signals"));
        // A panel's region just drawn: what it publishes is known before its first; what its board keeps back is none.
        let outputs = json!([{"signal": "@logic/panel-1/roi_frame", "published": true}, {"signal": "@logic/panel-1/roi_sum", "published": false}]);
        let drawn = json!({"board": {"panels": [{"panel": "panel-1", "form": {"outputs": outputs}}]}});
        for boards in [vec![board(&drawn)], vec![board(&state), Board { window: Some("figure-viewer-1".into()), ..board(&drawn) }]] {
            assert!(ask(json!({"signal": "@logic/panel-1/roi_frame"}), &boards, &runtime).0.is_ok());
            assert!(ask(json!({"signal": "@logic/panel-1/roi_sum"}), &boards, &runtime).0.is_err());
        }
    }

    /// A wait on what is taken away is answered as whoever names it now is, not by its time running out. What a panel has
    /// yet to make comes with more of what that shows; a signal that nobody publishes (an opened Figure's) gets nothing more.
    #[test]
    fn a_wait_ends_with_what_it_is_on() {
        const REGION: &str = "@logic/panel-1/roi_frame";
        const FRAMES: &str = "@logic/camera/frames";
        let (runtime, now) = (Runtime::new(), Instant::now());
        let mut live = json!({"panels": [{"id": "panel-1", "binding": {"signal": FRAMES}}],
            "board": {"panels": [{"panel": "panel-1", "form": {"outputs": [{"signal": REGION, "published": true}]}}]}});
        let (mut waits, mut others) = (Vec::new(), Vec::new());
        let answers = [&mut waits, &mut others].map(|waits| {
            let (wait, answer) = ask(json!({"signal": REGION}), &[board(&live)], &runtime);
            waits.push(wait.unwrap());
            answer
        });
        look(&live, &[FRAMES], &runtime, &mut waits, now, &|_| None);
        assert!(answers[0].try_recv().is_err(), "the camera goes on");
        look(&live, &[], &runtime, &mut waits, now, &|_| None);
        assert_eq!(answers[0].try_recv().unwrap().unwrap().json, json!({"timed_out": false, "reached": false, "newest": null}));
        live["board"]["panels"] = json!([]);
        look(&live, &[FRAMES], &runtime, &mut others, now, &|_| None);
        assert_eq!(answers[1].try_recv().unwrap().unwrap_err(), no_signal(REGION));
        let schema = scalar();
        let figure = runtime.begin("figure", vec![Declaration { signal: "@figure/1/data".into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        commit(&runtime, &figure, "@figure/1/data", &schema, 0);
        runtime.seal(&figure, json!({})).unwrap();
        let (wait, answer) = ask(json!({"signal": "@figure/1/data"}), &[board(&live)], &runtime);
        look(&live, &[], &runtime, &mut vec![wait.unwrap()], now, &|_| None);
        let answer = answer.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["timed_out"], &answer["newest"]["ordinal"]), (&json!(false), &json!(false), &json!(0)));
    }

    fn scalar() -> Arc<DatasetSchema> {
        let (one, value) = (Domain::new(vec![1], vec![], vec![]).unwrap(), Axis::new("zlc_data.scalar".into(), "value".into(), "scalar".into(),
            Coordinates::Numeric(OwnedBuffer::from_vec(vec![0_i64]).into()), None, None, None, None).unwrap());
        DatasetSchema::new(one.clone(), one, Domain::dense(vec![1], vec![value]).unwrap(),
            ValueSchema::new(DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap()
    }

    fn commit(runtime: &Runtime, run: &Generation, signal: &str, schema: &Arc<DatasetSchema>, ordinal: u64) {
        let data = DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![1.0_f64]).into(), Validity::Uniform(true), None).unwrap();
        runtime.commit(run, &Bundle { inputs: vec![Input::Event { signal: signal.into(), ordinal, data, origin: None, shot_time: None }], metadata: json!({}), parents: vec![] }).unwrap();
    }

    /// A panel command answers with what its panels are now, not with their forms.
    #[test]
    fn a_panel_commands_reply_says_what_its_panels_are() {
        let (mut live, figure) = held();
        live["request"] = json!(7);
        let answer = |name: &str, params: Value, new: Option<&str>, accepted: &Value| {
            let (reply, answers) = mpsc::channel();
            let mut asked = Asked::default();
            asked.ask(7, &call(name, params, reply), None);
            if let Some(panel) = new { makes(&mut asked, &json!({"id": 7}), panel); }
            settle(accepted, &mut asked);
            answers.recv().unwrap().unwrap().json
        };
        // The panel it made and no other, whatever else came on the board meanwhile (a run's own preview); an Edit's copy, not the panel it is of.
        let told = |reply: Value| reply["panels"].as_array().unwrap().iter().map(|row| row["id"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
        assert_eq!(told(answer("add_panel", json!({"kind": "curve"}), Some("panel-2"), &live)), ["panel-2"]);
        assert_eq!(told(answer("edit_panel", json!({"panel": "panel-1"}), Some("edit-1"), &live)), ["edit-1"]);
        // One of a Figure Viewer's is told from its document, which comes as a section of its own; what opens one, of all its panels.
        let shown = json!([{"id": "figure-1-1", "name": "data", "kind": "curve", "size": "2x2"}]);
        let viewer = json!({"request": 7, "viewer": figure});
        assert_eq!(answer("configure", json!({"panel": "figure-1-1"}), None, &viewer), json!({"panels": shown}));
        assert_eq!(answer("open", json!({"path": "a.npz"}), None, &viewer), json!({"panels": shown}));
    }

    /// A remote save onto files already there is refused, naming them and the flag; what it wrote is its reply.
    #[test]
    fn a_save_onto_existing_files_is_refused_naming_them() {
        let both = json!({"request": 7, "error": null, "panels": [], "saved": {"exists": ["C:\\d\\a.png", "C:\\d\\a.npz"]}});
        assert_eq!(answer(true, &both).unwrap_err(), "Nothing was saved: C:\\d\\a.png and C:\\d\\a.npz already exist. Pass overwrite: true to write over them.");
        let one = json!({"request": 7, "error": null, "panels": [], "saved": {"exists": ["C:\\d\\a.npz"]}});
        assert_eq!(answer(true, &one).unwrap_err(), "Nothing was saved: C:\\d\\a.npz already exists. Pass overwrite: true to write over it.");
        let written = json!({"request": 7, "error": null, "panels": [], "saved": ["C:\\d\\a.png", "C:\\d\\a.npz"]});
        assert_eq!(answer(true, &written).unwrap()["saved"], json!(["C:\\d\\a.png", "C:\\d\\a.npz"]));
        // Another command answered after a refused save is not that refusal.
        let reply = answer(false, &both).unwrap();
        assert!(reply.get("saved").is_none(), "{reply}");
    }
}
