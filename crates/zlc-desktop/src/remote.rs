//! AI clients on the instrument's one command queue.
//!
//! A call that comes through the door (`zlc_bus::door`) becomes the same command
//! event the window sends, marked with its origin; the window's validation, queue
//! and completion path then run unchanged, and the call is answered when the
//! instrument state reports that request settled. Queries are answered from the
//! accepted state, the runtime and the last accepted front of each panel.
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Instant;

use serde_json::{Map, Value, json};
use zlc_bus::catalog::{GetState, ListRuns, ListSignals, RunMilestone, RunRef, StateSection, Timeout, Wait};
use zlc_bus::door::{self, Host, ToolOutput};
use zlc_core::control::Origin;
use zlc_core::rows::{self, line};
use zlc_core::runtime::{Moment, PublicationKey, Runtime, Seen, SignalDescription, Stale, Standing};
use zlc_core::schema::{DatasetSchema, DomainRole};
use zlc_workbench::{Workbench, split_signal};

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

/// Why a panel draws nothing more by itself, if it does not.
pub type Rests<'a> = dyn Fn(&str) -> Option<String> + 'a;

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
/// be, and what is missing. Of a run that is named, whatever there is.
pub fn taken(runtime: &Runtime, params: &Value, then: &Moment, rests: &Rests) -> Result<Taken, Turn> {
    let asked = readers::asked(params).map_err(Turn::Never)?;
    let latest = readers::latest(runtime, &asked);
    let seen = latest.as_ref().ok().map(|(_, publication)| publication.seen());
    if asked.generation.is_none() && runtime.behind(&asked.signal, seen.as_ref(), then) {
        return Err(owed(runtime, &asked.signal, rests).unwrap_or_else(|| Turn::Later(format!("{} is not as far yet as it was when it was asked", asked.signal))));
    }
    latest.and_then(|latest| Taken::of(runtime, asked, latest)).map_err(Turn::Never)
}

/// When what is owed of `signal` comes (`Standing::Owed`), and what that is; None: nothing is. What a panel makes as it
/// draws comes never while that draws nothing.
fn owed(runtime: &Runtime, signal: &str, rests: &Rests) -> Option<Turn> {
    let (awaited, source) = runtime.awaited(signal)?;
    let stands = runtime.newest(signal).map(|key| format!(". What stands of {signal} is of before: read_signal {{signal, generation: \"{}\"}}", key.generation.as_uuid())).unwrap_or_default();
    if let Some(still) = undrawn(runtime, &awaited, rests).into_iter().find(|still| still.0 == awaited) { return Some(Turn::Never(still.1 + &stands)); }
    Some(Turn::Later(match source {
        None => format!("A run that is to publish {awaited} was started and has published nothing of it yet"),
        Some(source) => format!("{awaited} is still being made of the newest of {source}"),
    } + " (wait {signal} ends once there is more)" + &stands))
}

/// Of what `signal` is made of, itself first, that of which no more comes by itself: a panel makes it as it draws
/// (`Runtime::drawn`), and draws nothing. Each with why.
fn undrawn(runtime: &Runtime, signal: &str, rests: &Rests) -> Vec<(Arc<str>, String)> {
    runtime.drawn(signal).into_iter().filter_map(|of| {
        let panel = split_signal(&of)?.0;
        let why = format!("{of} is made as {panel} draws: {}", rests(panel)?);
        Some((of, why))
    }).collect()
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

/// A remote client's relative file paths are the workspace's (v2: workspace-relative), as the workbench reads its own.
pub fn workspace_paths(params: &mut Value, root: &std::path::Path) {
    let Some(object) = params.as_object_mut() else { return };
    for key in ["path", "document"] {
        if let Some(Value::String(path)) = object.get_mut(key) {
            if !path.is_empty() && std::path::Path::new(path.as_str()).is_relative() { *path = root.join(&*path).display().to_string(); }
        }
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
pub fn command_for(call: &RemoteCall, id: u64, row: Option<&Value>, root: &std::path::Path) -> Result<Value, String> {
    let mut command = call.params.clone();
    workspace_paths(&mut command, root);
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

/// A client's wait: until a signal has newer data or a node's run a milestone, or `until`. `signal`: with its newest
/// publication when the wait began; `run`: only that run of the node; `past`: the ended run the node had when the wait
/// began, unless it was at rest; `viewer`: the window of the Figure Viewer whose board holds the node, None for the live
/// board. `owed`: a run of the node was to come since; `rested`: of the signal, and of the node, whether nothing more
/// was to come when that was last looked at.
pub struct Waiter { viewer: Option<String>, signal: Option<(String, Option<PublicationKey>)>, node: Option<(String, RunMilestone)>,
                    run: Option<String>, past: Option<Value>, owed: bool, rested: [bool; 2], pub until: Instant, reply: Reply }

impl Waiter {
    /// The state of the board it waits on; None once its Figure Viewer has closed.
    fn board<'a>(&self, live: &'a Value, viewers: &[(String, &'a Value)]) -> Option<&'a Value> {
        let Some(window) = &self.viewer else { return Some(live) };
        viewers.iter().find(|(open, _)| open == window).map(|(_, state)| *state)
    }

    /// What it names that is not there (`board`: its board's state), said as whoever names it is told.
    fn missing(&self, board: &Value, known: impl Fn(&str) -> bool) -> Option<String> {
        self.node.as_ref().filter(|(node, _)| node_row(board, node).is_none()).map(|(node, _)| no_node(node))
            .or_else(|| self.signal.as_ref().filter(|(signal, _)| !known(signal)).map(|(signal, _)| no_signal(signal)))
    }
}

/// Whether there is such a signal; one still to begin is known by what will publish it.
fn known(signal: &str, live: &Value, viewers: &[(String, &Value)], runtime: &Runtime) -> bool {
    publisher(signal, live, viewers).is_some() || runtime.signals().iter().any(|held| &*held.signal == signal)
}

fn node_row<'a>(accepted: &'a Value, node: &str) -> Option<&'a Value> { accepted["logic"].as_array()?.iter().find(|row| row["node_id"] == node) }

/// The node's run row, from the logic section of the accepted state.
fn node_run<'a>(accepted: &'a Value, node: &str) -> Option<&'a Value> { node_row(accepted, node).map(|row| &row["run"]).filter(|run| run.is_object()) }

/// The run a wait watches: the node's run, unless it is the one that had ended before the wait began.
fn watched<'a>(accepted: &'a Value, waiter: &Waiter) -> Option<&'a Value> {
    waiter.node.as_ref().and_then(|(node, _)| node_run(accepted, node)).filter(|run| waiter.past.as_ref().is_none_or(|past| run["run"] != *past))
}

fn terminal(run: &Value) -> bool { matches!(run["state"].as_str(), Some("completed" | "stopped" | "failed")) }

/// Whether the run is as `until` says; one that is stopping is not ready any more.
fn reached(run: &Value, until: RunMilestone) -> bool {
    match until {
        RunMilestone::Ready => run["ready"] == true && run["state"] == "running",
        RunMilestone::Request => run["request"].is_object(),
        RunMilestone::Completed => run["state"] == "completed",
    }
}

/// Whether a node wait is answered now: reached, ended, or the run asks the operator (v2: a review
/// releases the wait so it can be answered).
fn settled(run: &Value, until: RunMilestone) -> bool { reached(run, until) || terminal(run) || run["request"].is_object() }

/// The wait a call asks for, on the board that holds the node it names: the live one, or one of the open Figure Viewers'.
pub fn waiter(call: &RemoteCall, live: &Value, viewers: &[(String, &Value)], runtime: &Runtime) -> Result<Waiter, String> {
    let asked: Wait = serde_json::from_value(call.params.clone()).map_err(|error| error.to_string())?;
    let node = asked.node.as_deref();
    let holds = |state: &Value| node.is_none_or(|node| node_row(state, node).is_some());
    let (viewer, accepted) = if holds(live) { (None, live) } else {
        viewers.iter().find(|(_, state)| holds(state)).map(|(window, state)| (Some(window.clone()), *state)).ok_or_else(|| no_node(node.unwrap_or_default()))?
    };
    let signal = asked.signal.as_deref().map(|signal| known(signal, live, viewers, runtime)
        .then(|| (signal.to_owned(), runtime.newest(signal))).ok_or_else(|| no_signal(signal))).transpose()?;
    let node = node.map(|node| (node.to_owned(), asked.until.unwrap_or_default()));
    let run = asked.run;
    let mut past = None;
    if let Some((node, _)) = &node {
        let row = node_row(accepted, node).expect("the board that holds it");
        if row["phase"] == "idle" && !row["run"].is_object() { return Err(format!("{node} has no run to wait for, and none was asked for: {}", row["status"].as_str().unwrap_or("not started"))); }
        if let Some(run) = &run {
            if node_run(accepted, node).is_none_or(|current| current["run"] != run.as_str()) {
                return Err(format!("{run} is not {node}'s current run; read get_state {{node}} for the run it has now"));
            }
        }
        // Started (or following) but its new run has not begun: the ended run shown is not the one waited for, if one is to come (`check_waiters`).
        if run.is_none() && matches!(row["phase"].as_str(), Some("waiting" | "following")) && row["run"].is_object() && terminal(&row["run"]) {
            past = Some(row["run"]["run"].clone());
        }
    } else if run.is_some() { return Err("run names one run of node; give node too".into()); }
    if signal.is_none() && node.is_none() { return Err("wait needs node and/or signal".into()); }
    Ok(Waiter { viewer, signal, node, run, past, owed: false, rested: [false; 2], until: Instant::now() + asked.timeout_seconds.unwrap_or_default().0, reply: call.reply.clone() })
}

/// Which publication of a signal it is, as read_signal names it.
pub fn publication(key: &PublicationKey) -> Value { json!({"generation": key.generation.as_uuid().to_string(), "revision": key.revision, "ordinal": key.ordinal}) }

/// Who publishes a signal: a node, by its row; or a panel whose region or fit it is of, by the signal that shows.
enum Publisher<'a> { Node(&'a Value), Panel(&'a str) }

/// Who publishes `signal`, on whichever board it is.
fn publisher<'a>(signal: &str, live: &'a Value, viewers: &[(String, &'a Value)]) -> Option<Publisher<'a>> {
    let named = |outputs: &Value| outputs.as_array().into_iter().flatten().any(|output| output["signal"] == signal && output["published"] != false);
    std::iter::once(live).chain(viewers.iter().map(|(_, state)| *state)).find_map(|state| {
        let find = |rows: &'a Value, is: &dyn Fn(&Value) -> bool| rows.as_array().and_then(|rows| rows.iter().find(|row| is(row)));
        find(&state["logic"], &|row| named(&row["outputs"])).map(Publisher::Node).or_else(|| {
            let panel = &find(&state["board"]["panels"], &|row| named(&row[rows::FORM]["outputs"]))?["panel"];
            Some(Publisher::Panel(find(&state["panels"], &|row| row["id"] == *panel).and_then(|row| row["binding"]["signal"].as_str()).unwrap_or_default()))
        })
    })
}

/// Whether no more of a signal comes until somebody starts something: what stands of it is its last, and so is what a
/// panel is to make it of; and nobody on the way to it has been asked to start (its run is yet to be: the core knows of
/// it from then on). Nor does more come of a signal nobody publishes (an opened Figure's), nor of what is `undrawn`.
fn ended(signal: &str, live: &Value, viewers: &[(String, &Value)], runtime: &Runtime, rests: &Rests) -> bool {
    let still: Vec<Arc<str>> = undrawn(runtime, signal, rests).into_iter().map(|(of, _)| of).collect();
    let (mut signal, mut passed, mut shown) = (signal, BTreeSet::new(), true);
    while passed.insert(signal) {
        if still.iter().any(|of| **of == *signal) { return true; }
        if shown && runtime.standing_while(signal, &still) != Standing::Settled { return false; }
        (signal, shown) = match publisher(signal, live, viewers) {
            None => return true,
            Some(Publisher::Panel(shows)) => (shows, true),
            Some(Publisher::Node(row)) => match row["phase"].as_str() {
                Some("idle") => return true,
                Some("following") => (row["follows"].as_str().unwrap_or_default(), false),
                _ => return false,
            },
        };
    }
    true
}

/// Whether the node has no run to come until somebody starts something: it is idle, or no more comes of what it makes of
/// what it follows.
fn at_rest(row: &Value, live: &Value, viewers: &[(String, &Value)], runtime: &Runtime, rests: &Rests) -> bool {
    match row["phase"].as_str() {
        Some("idle") => true,
        Some("following") => row["outputs"].as_array().into_iter().flatten().filter_map(|output| output["signal"].as_str()).all(|signal| ended(signal, live, viewers, runtime, rests)),
        _ => false,
    }
}

/// Answer the waits that have what they wait for, that can have it no more, or whose time is up. The runtime is ahead of
/// the rows, which say what the window has been told: that no more is to come is answered once it was so at an earlier
/// look and the rows say all there was to tell by then (`told`: nothing sent is left to be taken up, or to be shown).
pub fn check_waiters(live: &Value, viewers: &[(String, &Value)], runtime: &Runtime, waiters: &mut Vec<Waiter>, now: Instant, rests: &Rests, told: bool) {
    waiters.retain_mut(|waiter| {
        let Some(accepted) = waiter.board(live, viewers) else {
            let _ = waiter.reply.send(Err(closed(waiter.viewer.as_deref().unwrap_or_default())));
            return false;
        };
        if let Some(missing) = waiter.missing(accepted, |signal| known(signal, live, viewers, runtime)) {
            let _ = waiter.reply.send(Err(missing));
            return false;
        }
        let mut run = watched(accepted, waiter);
        // Another run of the node replaced the one waited on.
        let current = waiter.run.as_ref().is_none_or(|named| run.is_some_and(|run| run["run"] == named.as_str()));
        let newest = waiter.signal.as_ref().and_then(|(signal, _)| runtime.newest(signal));
        let published = waiter.signal.as_ref().is_none_or(|(_, before)| newest.is_some() && newest != *before);
        // The signal nothing more has come of yet, and the node whose run has not.
        let signal = waiter.signal.as_ref().filter(|_| !published).map(|(signal, _)| signal.as_str());
        let row = waiter.node.as_ref().filter(|_| run.is_none()).and_then(|(node, _)| node_row(accepted, node));
        let resting = [signal.is_some_and(|signal| ended(signal, live, viewers, runtime, rests)), row.is_some_and(|row| at_rest(row, live, viewers, runtime, rests))];
        let [no_data, no_run] = [0, 1].map(|part| told && resting[part] && waiter.rested[part]);
        waiter.rested = resting;
        waiter.owed |= row.is_some() && !resting[1];
        // At rest since it was asked: the run it has is the one.
        if no_run && !waiter.owed && waiter.past.take().is_some() { run = watched(accepted, waiter); }
        let no_run = no_run && run.is_none();
        let met = published && waiter.node.as_ref().is_none_or(|(_, until)| run.is_some_and(|run| settled(run, *until)));
        let rest = no_data || no_run;
        if !met && current && !rest && now < waiter.until { return true; }
        let mut report = json!({"timed_out": !met && current && !rest,
            "reached": met && current && waiter.node.as_ref().is_none_or(|(_, until)| run.is_some_and(|run| reached(run, *until)))});
        if waiter.signal.is_some() { report["newest"] = json!(newest.as_ref().map(publication)); }
        if waiter.node.is_some() { report["still_current"] = json!(current); }
        // Whose run it was that gives no more of the signal, where that is a node's.
        let last = signal.filter(|_| no_data).and_then(|signal| match publisher(signal, live, viewers)? { Publisher::Node(row) => Some(&row["run"]), Publisher::Panel(_) => None });
        if let Some(run) = run.or(last.filter(|run| run.is_object())) { report["run"] = run.clone(); }
        let undrawn = signal.filter(|_| no_data).and_then(|signal| undrawn(runtime, signal, rests).into_iter().next()).map(|(_, why)| why);
        if let Some(why) = undrawn.or_else(|| row.filter(|_| no_run).map(runless)) { report["note"] = json!(why); }
        let _ = waiter.reply.send(Ok(ToolOutput { json: report, png: None }));
        false
    });
}

/// Why the node came to rest without a run, in its row's words.
fn runless(row: &Value) -> String {
    let why = if row["state"] == "idle" { "it was stopped before one began" } else { row["status"].as_str().unwrap_or_default() };
    format!("No run of {} came: {why}", row["node_id"].as_str().unwrap_or_default())
}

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
    Ok(json!({"runs": runs.iter().map(|run| line(run, &["/run", "/state", "/started_at", "/ended_at", "/error/message"])).collect::<Vec<_>>()}))
}

/// `get_run`: the run named, whole, of whichever workbench.
pub fn get_run<'a>(mut workbenches: impl Iterator<Item = &'a Workbench>, params: &Value) -> Result<Value, String> {
    let asked: RunRef = serde_json::from_value(params.clone()).map_err(|error| error.to_string())?;
    workbenches.find_map(|workbench| workbench.get_run(&asked.run)).ok_or_else(|| format!("No run {:?} in this session (list_runs names them)", asked.run))
}

fn no_signal(named: &str) -> String { format!("No signal {named:?} (list_signals names the signals)") }
fn no_node(named: &str) -> String { NODES.none(named) }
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
        let told = command_for(&call("configure", given, mpsc::channel().0), 7, row(states.iter(), "figure-1-2"), std::path::Path::new("")).unwrap();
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

    fn ask(params: Value, live: &Value, viewers: &[(String, &Value)], runtime: &Runtime) -> (Result<Waiter, String>, mpsc::Receiver<Result<ToolOutput, String>>) {
        let (reply, answers) = mpsc::channel();
        (waiter(&call("wait", params, reply), live, viewers, runtime), answers)
    }
    /// Look at the waits as the window's turn ends, and again once it has taken up all it was sent.
    fn check(live: &Value, viewers: &[(String, &Value)], runtime: &Runtime, waiters: &mut Vec<Waiter>, now: Instant) { look(live, viewers, runtime, waiters, now, &|_| None) }
    fn look(live: &Value, viewers: &[(String, &Value)], runtime: &Runtime, waiters: &mut Vec<Waiter>, now: Instant, rests: &Rests) {
        for told in [false, true] { check_waiters(live, viewers, runtime, waiters, now, rests, told); }
    }

    /// A wait is on the board that holds the node it names, and no other's state answers it: a live node's run is not
    /// over, nor another's, because a Figure stands open that has no such node; a Figure's is waited on in its Viewer.
    #[test]
    fn a_wait_is_answered_by_the_board_it_is_on_alone() {
        let (runtime, now) = (Runtime::new(), Instant::now());
        let (mut live, mut figure) = held();
        let row = |state: &str| json!([{"node_id": "figure-1-derive", "run": {"run": "figure-1-derive#1", "state": state}}]);
        live["logic"][0]["run"] = json!({"run": "camera#1", "state": "running"});
        figure["logic"] = row("running");
        let window = "figure-viewer-1".to_owned();
        let (run, ran) = ask(json!({"node": "camera", "run": "camera#1"}), &live, &[(window.clone(), &figure)], &runtime);
        let (of_figure, derived) = ask(json!({"node": "figure-1-derive"}), &live, &[(window.clone(), &figure)], &runtime);
        let (gone, closed) = ask(json!({"node": "figure-1-derive"}), &live, &[(window.clone(), &figure)], &runtime);
        let (mut waiters, mut second) = (vec![run.unwrap(), of_figure.unwrap()], vec![gone.unwrap()]);
        check(&live, &[(window.clone(), &figure)], &runtime, &mut waiters, now);
        assert_eq!(waiters.len(), 2, "neither run is over");
        figure["logic"] = row("completed");
        check(&live, &[(window.clone(), &figure)], &runtime, &mut waiters, now);
        let answer = derived.try_recv().unwrap().unwrap().json;
        assert_eq!(answer, json!({"timed_out": false, "reached": true, "still_current": true, "run": figure["logic"][0]["run"]}), "it says what was waited for");
        assert!(ran.try_recv().is_err());
        live["logic"][0]["run"] = json!({"run": "camera#1", "state": "completed"});
        check(&live, &[(window.clone(), &figure)], &runtime, &mut waiters, now);
        let answer = ran.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["still_current"], &answer["run"]["state"]), (&json!(true), &json!(true), &json!("completed")));
        assert!(waiters.is_empty());
        // A Viewer that closes answers the waits on it.
        check(&live, &[], &runtime, &mut second, now);
        assert_eq!(closed.try_recv().unwrap().unwrap_err(), "The window figure-viewer-1 was closed");
        // What no board has is refused, as get_state refuses it; nor is there a wait for nothing.
        for (params, refused) in [(json!({"node": "gone"}), &*no_node("gone")), (json!({}), "wait needs node and/or signal")] {
            assert_eq!(ask(params, &live, &[(window.clone(), &figure)], &runtime).0.err().unwrap(), refused);
        }
        // Nor is a run waited for that nobody asked for; one that is stopping is ready no more, and ends the wait when it has ended.
        live["logic"][1]["phase"] = json!("idle");
        live["logic"][1]["status"] = json!("Draft: Occupancy needs a source");
        assert_eq!(ask(json!({"node": "occupancy"}), &live, &[], &runtime).0.err().unwrap(),
                   "occupancy has no run to wait for, and none was asked for: Draft: Occupancy needs a source");
        live["logic"][0]["run"] = json!({"run": "camera#2", "state": "stopping", "ready": true});
        let (ready, answer) = ask(json!({"node": "camera", "until": "ready"}), &live, &[], &runtime);
        let mut waiters = vec![ready.unwrap()];
        check(&live, &[], &runtime, &mut waiters, now);
        assert!(answer.try_recv().is_err());
        live["logic"][0]["run"]["state"] = json!("stopped");
        check(&live, &[], &runtime, &mut waiters, now);
        assert_eq!(answer.try_recv().unwrap().unwrap().json["reached"], false);
        // Nor has one that failed completed.
        live["logic"][0]["run"] = json!({"run": "camera#3", "state": "failed", "error": "unplugged"});
        let (completed, answer) = ask(json!({"node": "camera"}), &live, &[], &runtime);
        check(&live, &[], &runtime, &mut vec![completed.unwrap()], now);
        let answer = answer.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["timed_out"], &answer["run"]["error"]), (&json!(false), &json!(false), &json!("unplugged")));
    }

    /// A processor at rest is waited for as any node at rest is: its last run is the one. While its source has more to
    /// give, or it is still to be told of, that is waited for; and where none comes, that is said at once.
    #[test]
    fn a_wait_on_a_processor_at_rest_is_answered_by_its_last_run() {
        const FRAMES: &str = "@logic/camera/frames";
        const LEVEL: &str = "@logic/derive/level";
        let (runtime, schema, now) = (Runtime::new(), scalar(), Instant::now());
        let begin = || runtime.begin("camera", vec![Declaration { signal: FRAMES.into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        let derive = |camera: &Generation| {
            let made = runtime.begin_consuming("derive", vec![Declaration { signal: LEVEL.into(), schema: schema.clone(), storage: Storage::Latest }], json!({}), FRAMES.into(), Some(camera.id()), None).unwrap();
            commit(&runtime, &made, LEVEL, &schema, 0);
            runtime.seal(&made, json!({})).unwrap();
        };
        // The derivation follows the camera, whatever its draft now says.
        let board = |camera: &str, derived: Value| json!({"panels": [], "logic": [
            {"node_id": "camera", "phase": camera, "run": null, "outputs": [{"signal": FRAMES}]},
            {"node_id": "derive", "phase": "following", "state": "running", "status": "following Camera/frames (source stopped) · edited", "edited": true, "source_signal": "@logic/other/frames",
             "follows": FRAMES, "run": derived, "outputs": [{"signal": LEVEL}]}]});
        let ran = |number: u32, state: &str| json!({"run": format!("derive#{number}"), "state": state});
        let wait = |live: &Value| { let (wait, answer) = ask(json!({"node": "derive"}), live, &[], &runtime); (vec![wait.unwrap()], answer) };
        // It has had no run, and there is nothing to make one of.
        let live = board("idle", Value::Null);
        let (mut waits, answer) = wait(&live);
        check(&live, &[], &runtime, &mut waits, now);
        assert_eq!(answer.try_recv().unwrap().unwrap().json, json!({"timed_out": false, "reached": false, "still_current": true,
            "note": "No run of derive came: following Camera/frames (source stopped) · edited"}));
        let camera = begin();
        commit(&runtime, &camera, FRAMES, &schema, 0);
        derive(&camera);
        runtime.seal(&camera, json!({})).unwrap();
        // The camera has ended and what was made of it is there: its last run is the one.
        let live = board("idle", ran(1, "completed"));
        let (mut waits, answer) = wait(&live);
        check(&live, &[], &runtime, &mut waits, now);
        assert_eq!(answer.try_recv().unwrap().unwrap().json, json!({"timed_out": false, "reached": true, "still_current": true, "run": ran(1, "completed")}));
        // Its row has not been told of its newest run yet: that is the one, not the last it says.
        let (mut waits, answer) = wait(&live);
        check_waiters(&live, &[], &runtime, &mut waits, now, &|_| None, false);
        check_waiters(&board("idle", ran(2, "running")), &[], &runtime, &mut waits, now, &|_| None, true);
        assert!(answer.try_recv().is_err(), "it goes on");
        check(&board("idle", ran(2, "failed")), &[], &runtime, &mut waits, now);
        assert_eq!(answer.try_recv().unwrap().unwrap().json, json!({"timed_out": false, "reached": false, "still_current": true, "run": ran(2, "failed")}));
        // The camera goes: the run that is made of that is waited for, and there is none when it came to nothing.
        let (going, live) = (board("running", ran(2, "completed")), board("idle", ran(2, "completed")));
        let ((mut waits, answer), (mut nothing, told)) = (wait(&going), wait(&going));
        check(&going, &[], &runtime, &mut waits, now);
        check(&going, &[], &runtime, &mut nothing, now);
        assert!(answer.try_recv().is_err() && told.try_recv().is_err());
        check(&board("idle", ran(3, "completed")), &[], &runtime, &mut waits, now);
        assert_eq!(answer.try_recv().unwrap().unwrap().json["run"], ran(3, "completed"));
        check(&live, &[], &runtime, &mut nothing, now);
        let answer = told.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["timed_out"], answer.get("run"), answer["note"].is_string()), (&json!(false), &json!(false), None, true), "not by the run before");
        // Nor is a Start that came to nothing answered by the run before it.
        let camera = |phase: &str, state: &str, status: &str| json!({"panels": [], "logic": [{"node_id": "camera", "phase": phase, "state": state, "status": status, "run": {"run": "camera#1", "state": "completed"}}]});
        for (state, status, why) in [("error", "The camera is gone", "The camera is gone"), ("idle", "completed", "it was stopped before one began")] {
            let live = camera("waiting", "running", "starting once the draft is checked");
            let (wait, answer) = ask(json!({"node": "camera"}), &live, &[], &runtime);
            let mut waits = vec![wait.unwrap()];
            check(&live, &[], &runtime, &mut waits, now);
            assert!(answer.try_recv().is_err());
            check(&camera("idle", state, status), &[], &runtime, &mut waits, now);
            assert_eq!(answer.try_recv().unwrap().unwrap().json, json!({"timed_out": false, "reached": false, "still_current": true, "note": format!("No run of camera came: {why}")}));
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
            What stands of @logic/camera/frames is of before: read_signal {{signal, generation: \"{}\"}}", run.id().as_uuid())));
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
        let read = |signal: &str, then: &Moment| taken(&runtime, &json!({"signal": signal}), then, &rests).map(|taken| taken.told(&root).unwrap().json);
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
        let camera = expose(1);
        draw(&camera);
        let (before, live) = (runtime.moment(CENTER), json!({"panels": [{"id": "panel-1", "binding": {"signal": FRAMES}}],
            "board": {"panels": [{"panel": "panel-1", "form": {"outputs": [{"signal": CENTER, "published": true}]}}]},
            "logic": [{"node_id": "camera", "phase": "running", "run": {"run": "camera#1", "state": "running"}, "outputs": [{"signal": FRAMES}]}]}));
        assert_eq!(read(CENTER, &before).unwrap()["ordinal"], 0);
        // The next run: what stands of the fit is of the one before.
        runtime.seal(&camera, json!({})).unwrap();
        let camera = expose(2);
        let then = runtime.moment(CENTER);
        assert_eq!(read(FRAMES, &runtime.moment(FRAMES)).unwrap()["ordinal"], 1);
        let held = runtime.newest(CENTER).unwrap().generation.as_uuid().to_string();
        let stands = format!(". What stands of {CENTER} is of before: read_signal {{signal, generation: \"{held}\"}}");
        assert_eq!(read(CENTER, &then).err(), Some(Later(format!("{CENTER} is still being made of the newest of {FRAMES} (wait {{signal}} ends once there is more){stands}"))));
        assert!(read(CENTER, &before).is_ok(), "started after that was asked");
        let wait = || { let (wait, answer) = ask(json!({"signal": CENTER}), &live, &[], &runtime); (vec![wait.unwrap()], answer) };
        let (mut waits, answer) = wait();
        look(&live, &[], &runtime, &mut waits, Instant::now(), &rests);
        assert!(answer.try_recv().is_err(), "it is drawn");
        paused.set(true);
        let why = format!("{CENTER} is made as panel-1 draws: the board is paused");
        assert_eq!(read(CENTER, &then).err(), Some(Never(why.clone() + &stands)));
        look(&live, &[], &runtime, &mut waits, Instant::now(), &rests);
        assert_eq!(answer.try_recv().unwrap().unwrap().json, json!({"timed_out": false, "reached": false, "note": why, "newest": publication(&runtime.newest(CENTER).unwrap())}));
        assert_eq!(taken(&runtime, &json!({"signal": CENTER, "generation": held}), &then, &rests).ok().unwrap().told(&root).unwrap().json["generation"], json!(held));
        paused.set(false);
        draw(&camera);
        assert!(read(CENTER, &then).is_ok());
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
    /// start, answers it. It ends with that node at rest, when nothing more comes, and when its time is up.
    #[test]
    fn a_wait_for_data_is_for_data_to_come() {
        const FRAMES: &str = "@logic/camera/frames";
        let runtime = Runtime::new();
        let schema = scalar();
        let begin = || runtime.begin("camera", vec![Declaration { signal: FRAMES.into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        let shot = |run: &Generation, ordinal: u64| commit(&runtime, run, FRAMES, &schema, ordinal);
        let camera = |phase: &str, run: Value| json!({"panels": [], "logic": [{"node_id": "camera", "phase": phase, "run": run, "outputs": [{"signal": FRAMES}]}]});
        let mut waiters = Vec::new();
        let wait = |waiters: &mut Vec<Waiter>, live: &Value, params: Value| { let (wait, answer) = ask(params, live, &[], &runtime); waiters.push(wait.unwrap()); answer };
        // Its node has never run, and is starting: the signal is not there yet.
        let live = camera("waiting", Value::Null);
        let first = wait(&mut waiters, &live, json!({"signal": FRAMES}));
        let run = begin();
        check(&live, &[], &runtime, &mut waiters, Instant::now());
        assert!(first.try_recv().is_err(), "it has published nothing");
        shot(&run, 0);
        let live = camera("running", json!({"run": "camera#1", "state": "running"}));
        check(&live, &[], &runtime, &mut waiters, Instant::now());
        let answer = first.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["newest"]["ordinal"], answer.get("run")), (&json!(true), &json!(0), None));
        // It has data now; the run ends without more.
        let more = wait(&mut waiters, &live, json!({"signal": FRAMES}));
        runtime.seal(&run, json!({})).unwrap();
        check(&live, &[], &runtime, &mut waiters, Instant::now());
        assert!(more.try_recv().is_err());
        let live = camera("idle", json!({"run": "camera#1", "state": "failed", "error": "unplugged"}));
        check(&live, &[], &runtime, &mut waiters, Instant::now());
        let answer = more.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["timed_out"], &answer["run"]["error"]), (&json!(false), &json!(false), &json!("unplugged")));
        // Started again: the ended run's data, still shown, are not what comes.
        let live = camera("waiting", json!({"run": "camera#1", "state": "failed"}));
        let (again, short) = (wait(&mut waiters, &live, json!({"signal": FRAMES})), wait(&mut waiters, &live, json!({"signal": FRAMES, "timeout_seconds": 0.5})));
        let next = begin();
        check(&live, &[], &runtime, &mut waiters, Instant::now());
        assert!(again.try_recv().is_err() && short.try_recv().is_err(), "a run just begun has no data");
        check(&live, &[], &runtime, &mut waiters, Instant::now() + Duration::from_secs(1));
        assert_eq!((short.try_recv().unwrap().unwrap().json, again.try_recv().is_err()), (json!({"timed_out": true, "reached": false, "newest": null}), true));
        shot(&next, 0);
        check(&live, &[], &runtime, &mut waiters, Instant::now());
        assert_eq!(again.try_recv().unwrap().unwrap().json["reached"], true);
        assert!(ask(json!({"signal": "@logic/gone/frames"}), &live, &[], &runtime).0.err().unwrap().contains("list_signals"));
        // A panel's region just drawn: what it publishes is known before its first; what its board keeps back is none.
        let outputs = json!([{"signal": "@logic/panel-1/roi_frame", "published": true}, {"signal": "@logic/panel-1/roi_sum", "published": false}]);
        let board = json!({"panels": [], "logic": [], "board": {"panels": [{"panel": "panel-1", "form": {"outputs": outputs}}]}});
        let figure = [("figure-viewer-1".to_owned(), &board)];
        for (live, viewers) in [(&board, &[][..]), (&live, &figure[..])] {
            assert!(ask(json!({"signal": "@logic/panel-1/roi_frame"}), live, viewers, &runtime).0.is_ok());
            assert!(ask(json!({"signal": "@logic/panel-1/roi_sum"}), live, viewers, &runtime).0.is_err());
        }
    }

    /// A wait on what is taken away is answered as whoever names it now is, not by its time running out; a signal that
    /// nobody publishes (an opened Figure's) gets nothing more.
    #[test]
    fn a_wait_ends_with_what_it_is_on() {
        const REGION: &str = "@logic/panel-1/roi_frame";
        let (runtime, now) = (Runtime::new(), Instant::now());
        let mut live = json!({"panels": [{"id": "panel-1", "binding": {"signal": "@logic/camera/frames"}}],
            "board": {"panels": [{"panel": "panel-1", "form": {"outputs": [{"signal": REGION, "published": true}]}}]},
            "logic": [{"node_id": "camera", "phase": "running", "run": {"run": "camera#1", "state": "running"}, "outputs": [{"signal": "@logic/camera/frames"}]}]});
        let mut waits = Vec::new();
        let answers = [json!({"node": "camera"}), json!({"signal": REGION})].map(|params| {
            let (wait, answer) = ask(params, &live, &[], &runtime);
            waits.push(wait.unwrap());
            answer
        });
        check(&live, &[], &runtime, &mut waits, now);
        assert_eq!(waits.len(), 2);
        for section in ["panels", "logic"] { live[section] = json!([]); }
        live["board"]["panels"] = json!([]);
        check(&live, &[], &runtime, &mut waits, now);
        assert_eq!(answers.map(|answer| answer.try_recv().unwrap().unwrap_err()),
                   [no_node("camera"), no_signal(REGION)]);
        let schema = scalar();
        let figure = runtime.begin("figure", vec![Declaration { signal: "@figure/1/data".into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        commit(&runtime, &figure, "@figure/1/data", &schema, 0);
        runtime.seal(&figure, json!({})).unwrap();
        let (wait, answer) = ask(json!({"signal": "@figure/1/data"}), &live, &[], &runtime);
        check(&live, &[], &runtime, &mut vec![wait.unwrap()], now);
        let answer = answer.try_recv().unwrap().unwrap().json;
        assert_eq!((&answer["reached"], &answer["timed_out"], &answer["newest"]["ordinal"]), (&json!(false), &json!(false), &json!(0)));
    }

    /// One number, valid or not.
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
