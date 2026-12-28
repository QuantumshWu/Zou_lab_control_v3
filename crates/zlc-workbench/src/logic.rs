//! Logic rows and their runs: drafts and their admission, the running
//! configuration, device claims, follow intent of processors, task run
//! directories, operator requests and acquisition children. One state machine
//! per run (`Run::state`); the row's `state`/`status` are projections of it.
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde_json::{Map, Value, json};
use unicode_normalization::UnicodeNormalization;
use caseless::Caseless;

use zlc_core::control::{NODE_INSTANCE, node_instance};
use zlc_core::runtime::Seen;

use crate::apparatus::Reread;
use crate::{Host, RunSpec, SignalInfo, Ticket, TypeDescriptor, Workbench, fields, text, workspace};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Draft {
    pub values: Map<String, Value>,
    pub source_signal: String,
    pub device_keys: BTreeMap<String, String>,
    pub artifact_inputs: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Instance { Opening, Open, Failed(String) }

/// A start that waits for the runs holding its devices (or its own last run) to end, `frozen` what it was accepted with.
#[derive(Clone, Debug)]
pub struct PendingStart { pub frozen: Frozen, pub origin: String, pub acquisition: Option<(String, u64, String)>, pub prepared: Option<String> }

/// A processor started on a source that comes and goes keeps following it: the order the plugin host does it by, what
/// each run of it is started with, and the configuration that is of.
#[derive(Clone, Debug)]
pub struct Following { pub order: u64, pub spec: RunSpec, pub frozen: Frozen }

pub struct Node {
    pub id: String,
    pub name: String,
    pub type_id: String,
    pub draft: Draft,
    pub auto_preview: bool,
    /// Counts the draft's edits: its values, devices, files, source.
    pub revision: u64,
    /// Counts the checks of one draft: each change of the bench, each Check the operator asks for.
    pub check: u64,
    /// The check of the operator's last Check: nothing asked before it stands for it.
    pub rechecked: u64,
    /// The current, else the last, run.
    pub run: Option<String>,
    /// Counts the Starts of it that came to a run, or to following its source.
    pub begun: u64,
    /// A refused Start or a failed run; cleared by the next draft change.
    pub error: Option<String>,
    pub follow: Option<Following>,
    pub pending: Option<PendingStart>,
    pub preparing: Option<u64>,
    pub removing: bool,
    /// The panel each declared preview opened (`signal|kind` -> panel): while it is open it is
    /// that preview, whatever its kind or choices became since, and a later run opens no other.
    pub preview_panels: BTreeMap<String, String>,
    pub instance: Instance,
    /// Plugin query answers, the newest of each: name -> (the draft revision and check it stands
    /// for, answer). What the page draws and the issues it shows come from them, a newer draft's
    /// too until its own land.
    pub answers: BTreeMap<String, (Stamp, Result<Value, String>)>,
    /// What its plugin is asked, by kind: each draft query, each output's frames, its regions.
    pub(crate) asks: BTreeMap<String, Ask>,
    /// The workspace resources the draft names, read at its last change: field -> resolved value.
    pub resources: Map<String, Value>,
    /// Why a named resource could not be read (Start is refused while any).
    pub resource_issues: Vec<String>,
    /// The artifact inputs (paths as written) that were not there when the draft's files were read.
    pub missing_artifacts: Vec<String>,
    /// The draft's files being read off the owner turn (its ticket): every draft query is asked once
    /// they are.
    pub reading: Option<u64>,
    /// A Start's read of the files its configuration names: in flight, then its answer (what was read, the files).
    pub start_reading: Option<u64>,
    pub start_read: Option<(Value, Value)>,
    /// A Start that waits for the plugin to finish checking the draft: (origin, acquisition request,
    /// the check it was asked at: the answers asked since are what it waits for).
    pub start_after_check: Option<(String, Option<(String, u64, String)>, u64)>,
}

/// The node editor's model (`editor_facts`).
const EDITOR_FACTS: &str = "editor_facts";
/// A panel's region asks its producer what it sets: one kind of question of the node.
const SELECTION: &str = "selection_patch";

/// The draft revision and check a question is asked for (`Node::revision`, `Node::check`).
pub(crate) type Stamp = (u64, u64);

/// A question to a node's plugin: the draft and check it is asked for, the query, what it is
/// told, the state of each device its facts name (not told: a query reads a device live through
/// its proxy, and one opening may be told what one open is), and what its ticket is for.
#[derive(Clone, Debug)]
pub(crate) struct Question { stamp: Stamp, query: String, facts: Value, states: BTreeMap<String, crate::apparatus::LiveState>, purpose: Ticket }

impl Question {
    /// Whether it asks what `other` asks: told the same, of devices in the same states.
    fn same(&self, other: &Question) -> bool { self.facts == other.facts && self.states == other.states }
}

/// One kind of question of a node's plugin. One is in flight at a time: one asked meanwhile
/// waits for it to land, the newest only, so its plugin never holds more of a node's questions
/// than it has kinds.
#[derive(Clone, Debug, Default)]
pub(crate) struct Ask {
    /// In flight: its ticket and question.
    flying: Option<(u64, Question)>,
    /// To ask once the one in flight lands; or not answered (refused, expired, lost), asked again
    /// once the node's plugin answers a query of it, a Start waits for it, or its instance opens.
    waiting: Option<Question>,
    /// The question the newest answer answered.
    told: Option<Question>,
}

impl Node {
    /// A node on the board, drawn at once from its type's answers for its default draft (the
    /// catalogue's) until its own process answers its draft.
    pub(crate) fn new(id: String, name: String, type_id: String, draft: Draft, auto_preview: bool, descriptor: Option<&TypeDescriptor>) -> Self {
        let answers = descriptor.map(|item| item.node().answers.iter().map(|(query, answer)| (query.clone(), ((0, 0), Ok(answer.clone())))).collect()).unwrap_or_default();
        Node { id, name, type_id, draft, auto_preview, revision: 1, check: 0, rechecked: 0, run: None, begun: 0, error: None, follow: None,
               pending: None, preparing: None, removing: false, preview_panels: BTreeMap::new(), instance: Instance::Opening, answers, asks: BTreeMap::new(), resources: Map::new(), resource_issues: Vec::new(),
               missing_artifacts: Vec::new(), reading: None, start_reading: None, start_read: None, start_after_check: None }
    }

    /// Its Start was accepted and has not taken effect: it waits for the draft's check, its plugin's, or others' runs.
    pub(crate) fn starting(&self) -> bool { self.start_after_check.is_some() || self.preparing.is_some() || self.pending.is_some() }

    /// Why nothing began of what was asked of it.
    pub(crate) fn unbegun(&self) -> String { self.error.clone().unwrap_or_else(|| format!("{} was stopped before it began", self.name)) }

    /// The draft revision and check its questions are asked for now.
    fn stamp(&self) -> Stamp { (self.revision, self.check) }

    /// Whether `name`'s newest answer stands for this draft, asked at check `from` or after (and at
    /// the operator's last Check or after), and it is not asked again for the check it stands for
    /// (the page: `from` is this check; a Start waits for answers asked since its own, so a bench
    /// changing at each point of a scan delays it one round trip, not for good). The page goes on drawing the newest answers meanwhile (v2
    /// answered a draft at once), so a field an edit did not touch keeps its value, its choices
    /// and its words.
    fn checked(&self, name: &str, from: u64) -> bool {
        let Some((stamp, _)) = self.answers.get(name) else { return false };
        let again = self.asks.get(name).is_some_and(|ask| ask.flying.iter().map(|(_, question)| question).chain(&ask.waiting).any(|question| question.stamp == *stamp));
        stamp.0 == self.revision && stamp.1 >= from.max(self.rechecked) && !again
    }
}

/// One device a run uses (v2 DeviceClaim). A declared requirement takes its device
/// exclusively; a device the draft names for some of its fields (a scan's device axis,
/// v2's runtime claim) shares it, its fields protected. Two runs conflict only when
/// both claims on one device are exclusive (v2 `_conflict`).
#[derive(Clone, Debug, PartialEq)]
pub struct Claim { pub argument: String, pub device: String, pub protected: Option<Vec<String>>, pub exclusive: bool }

/// What a Start froze of the draft it started (v2 LogicCandidate): its effective values
/// and the devices it names. A restart from that configuration (queued, follow,
/// acquisition) uses them after the draft has moved on.
#[derive(Clone, Debug, PartialEq)]
pub struct Frozen { pub draft: Draft, pub values: Map<String, Value>, pub named: Vec<Claim>, pub resolved: Map<String, Value>, pub outputs: BTreeMap<String, String>, pub previews: Vec<crate::types::Preview> }

/// A reader's source bundle as its queries were last told it: what it was looked at for (each
/// member's run and whether it had published), and each member's signal with what was told of it.
pub(crate) struct SourceBundle { built: String, members: Vec<(String, Value)> }

impl SourceBundle {
    /// The `bundle` fact.
    fn told(&self) -> Value { Value::Array(self.members.iter().map(|(_, member)| member.clone()).collect()) }
}

/// Why a run's source run ended while it ran, when an upstream node's end explains it: the
/// words (`occupancy was stopped because it was restarted`, `occupancy failed: <its error>`), and the run
/// that asked for that end (a run's own acquisition restarts are no cause of its failure).
#[derive(Clone, Debug, PartialEq)]
pub struct SourceLost { pub cause: String, pub by: Option<String> }

pub struct Run {
    pub id: String,
    pub node: String,
    /// Which of its node's Starts it is of (`Node::begun`), and, of a processor that follows its source, the run of that it
    /// goes through.
    pub start: u64,
    pub of: Option<Seen>,
    /// starting, running, stopping, completed, stopped, failed.
    pub state: String,
    pub ready: bool,
    pub started_at: String,
    pub ended_at: Option<String>,
    pub progress: Option<Value>,
    pub request: Option<Value>,
    pub directory: Option<PathBuf>,
    pub artifacts: Vec<Value>,
    pub generation: Option<String>,
    pub stop_reason: Option<String>,
    /// Its source run ended under it because of an upstream node (a failure says so).
    pub source_lost: Option<SourceLost>,
    /// Why it failed, or how it had to be stopped: the one text of it, which its node's line, its node and its row say.
    pub error: Option<String>,
    pub claims: Vec<Claim>,
    pub frozen: Frozen,
    pub start_record: Option<Value>,
    /// Preview signals already shown, and the generation each had at Start.
    pub previewed: BTreeSet<String>,
    pub preview_baseline: BTreeMap<String, Option<String>>,
    /// Panels this (task) run opened for its previews; closed at its end.
    pub preview_panels: Vec<String>,
    /// (parent run, ticket, completion) when a parent asked for this run.
    pub acquisition: Option<(String, u64, String)>,
    /// Acquisition run IDs started by this run.
    pub children: Vec<String>,
    pub snapshot_owner: String,
    pub bench: Option<crate::bench::Bench>,
    /// The `run.json` written at its end.
    pub record: Option<Value>,
}

impl Run {
    pub fn terminal(&self) -> bool { matches!(self.state.as_str(), "completed" | "stopped" | "failed") }
    pub fn row(&self) -> Value {
        let mut row = json!({"run": self.id, "node_id": self.node, "state": self.state, "ready": self.ready, "started_at": self.started_at,
               "ended_at": self.ended_at, "directory": self.directory, "generation": self.generation, "stop_reason": self.stop_reason,
               "error": self.error});
        // Cloned, not serialized again by json! (a point review's request carries every candidate).
        row["progress"] = self.progress.clone().unwrap_or(Value::Null);
        row["request"] = self.request.clone().unwrap_or(Value::Null);
        row["artifacts"] = Value::Array(self.artifacts.clone());
        row
    }
}

/// A claim as Device Manager rows and Device Control show it.
pub struct ClaimView { pub node: String, pub node_name: String, pub run: String, pub protected: Option<Vec<String>>, pub exclusive: bool }

/// Who uses a device (v2 DeviceUseCoordinator): the runs that claim it, and the driver
/// outside the workbench that holds it (the Pulse Editor playing the sequencer).
pub struct DeviceUse { pub runs: Vec<ClaimView>, pub outside: Option<String> }

impl DeviceUse {
    /// Every user, by the name a sentence calls it: its nodes, then the outside driver.
    pub fn users(&self) -> Vec<String> {
        let mut users: Vec<String> = Vec::new();
        for user in self.runs.iter().map(|claim| claim.node_name.clone()).chain(self.outside.clone()) {
            if !users.contains(&user) { users.push(user); }
        }
        users
    }
}

/// v2 DeviceUseBusy's words.
pub(crate) fn in_use(users: &[String]) -> String { format!("device is in use by {}", users.join(", ")) }

/// v2 `logic_name_text`: words one space apart.
pub(crate) fn name_text(text: &str) -> String { text.split_whitespace().collect::<Vec<_>>().join(" ") }

pub(crate) fn name_key(text: &str) -> String { name_text(text).nfkc().default_case_fold().collect() }

/// v2 `logic_name_problem`: None when `text` may name `node` on a board of `others` (id, name).
pub(crate) fn name_problem<'a>(text: &str, node: &str, others: impl IntoIterator<Item = (&'a str, &'a str)>) -> Option<String> {
    if text.contains('/') || text.chars().any(|c| matches!(unicode_general_category::get_general_category(c),
        unicode_general_category::GeneralCategory::Control | unicode_general_category::GeneralCategory::Format
        | unicode_general_category::GeneralCategory::PrivateUse | unicode_general_category::GeneralCategory::Unassigned
        | unicode_general_category::GeneralCategory::Surrogate | unicode_general_category::GeneralCategory::LineSeparator
        | unicode_general_category::GeneralCategory::ParagraphSeparator)) {
        return Some("A name is one line of text without “/”.".into());
    }
    if text.is_empty() { return Some("A node needs a name.".into()); }
    let key = name_key(text);
    if key == "signals" { return Some("“signals” is a signal group; choose another name.".into()); }
    if names_a_panel(&key) { return Some(format!("“{text}” is how a panel is named; choose another name.")); }
    for (id, name) in others.into_iter().filter(|(id, _)| *id != node) {
        if name_key(name) == key { return Some(format!("Another node is already called “{name}”.")); }
        if name_key(id) == key { return Some(format!("“{id}” is another node's internal ID; choose another name.")); }
    }
    None
}

fn names_a_panel(text: &str) -> bool { text.strip_prefix("panel-").is_some_and(|digits| !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())) }

/// The draft fields whose values differ between two drafts.
fn changed_fields(before: &Map<String, Value>, after: &Map<String, Value>) -> Vec<String> {
    before.keys().chain(after.keys()).filter(|name| before.get(*name) != after.get(*name)).cloned().collect()
}

/// `@logic/<producer>/<output>`, split at the last `/` of the remainder.
pub fn split_signal(signal: &str) -> Option<(&str, &str)> {
    signal.strip_prefix("@logic/")?.rsplit_once('/').filter(|(producer, output)| !producer.is_empty() && !output.is_empty())
}

pub fn signal_key(producer: &str, output: &str) -> String { format!("@logic/{producer}/{output}") }

/// What a draft's check asks whenever the draft changes, and a Start waits for (PLUGIN_PROTOCOL §2);
/// admission that needs data or files runs in the plugin at Start. The editor's model is asked with
/// them ([`EDITOR_FACTS`]): it is shown, and decides nothing.
const DRAFT_QUERIES: [&str; 9] = ["declare_outputs", "declare_previews", "resolve_field_availability", "resolve_field_choices", "resolve_field_units", "resolve_defaults",
                                 "resolve_device_claims", ADMIT_SOURCE, ADMIT];
/// What the draft cannot compute from what its source published (v2 admit_source): asked
/// once every member of the source bundle has a schema; its answers are draft issues.
const ADMIT_SOURCE: &str = "admit_source";
/// What only the node's own code can say of the draft (v2 finalize_logic_draft): its values
/// projected by its schema, validator included; its resources (admit_resources); its artifact
/// files decoded. Every node answers it (the SDK); its answers are draft issues.
const ADMIT: &str = "admit";
/// The argument a device the draft names is claimed and passed as (`tunable:<key>`).
const TUNABLE: &str = "tunable:";
/// Asked per output; its answers feed the consumers' `source` fact.
const FRAMES_QUERY: &str = "describe_output_frames";
/// Why a run that makes way for its node's next start is stopped.
const RESTARTED: &str = "it was restarted";
/// A run asking the operator to set a physical axis by hand (v2 manual_axis_setting).
const MANUAL_AXIS: &str = "manual-axis";
/// Whether a draft can start: what a Start of it waits for, and what is wrong with it.
#[derive(Default)]
pub(crate) struct Admission {
    /// It is not checked yet: its plugin is starting, the files it names are being read, or its plugin has not answered for it.
    pub checking: Vec<String>,
    /// The devices it needs that are opening or reopening (Init/Apply in flight).
    pub opening: Vec<String>,
    /// What keeps it from starting, in v2's order.
    pub issues: Vec<String>,
}

impl Admission {
    /// Not everything it needs is in yet: a Start waits (v2's start_camera opened the camera, then started).
    pub(crate) fn waits(&self) -> bool { !self.checking.is_empty() || !self.opening.is_empty() }
}

/// The paths an artifact input names, as written (a path, or claims of `{path, frames}`; a
/// claim's empty path is one not chosen yet).
fn artifact_paths(value: &Value) -> Vec<String> {
    match value {
        Value::String(path) if !path.is_empty() => vec![path.clone()],
        Value::Array(claims) => claims.iter().filter_map(|claim| claim["path"].as_str().map(str::to_owned)).collect(),
        _ => Vec::new(),
    }
}

impl Workbench {
    pub(crate) fn node(&self, id: &str) -> Option<&Node> { self.nodes.iter().find(|node| node.id == id) }
    /// The node a signal comes from: the one that publishes it, or, of what a panel makes (a region, a fit), the one the
    /// signal it shows comes from.
    fn producer(&self, signal: &str, host: &dyn Host) -> Option<&Node> {
        let maker = |signal: &str| split_signal(signal).map(|(maker, _)| maker.split('/').next().unwrap_or(maker).to_owned());
        let mut from = maker(signal)?;
        if let Some(node) = self.node(&from) { return Some(node); }
        let panels = host.panels();
        for _ in &panels {
            from = maker(&panels.iter().find(|panel| panel.panel == from)?.signal)?;
            if let Some(node) = self.node(&from) { return Some(node); }
        }
        None
    }
    fn node_mut(&mut self, id: &str) -> Result<&mut Node, String> { self.nodes.iter_mut().find(|node| node.id == id).ok_or_else(|| format!("No logic node {id:?}")) }
    pub(crate) fn run(&self, id: &str) -> Option<&Run> { self.runs.iter().find(|run| run.id == id) }
    pub(crate) fn run_mut(&mut self, id: &str) -> Option<&mut Run> { self.runs.iter_mut().find(|run| run.id == id) }
    /// The type a node is made of, or why there is none.
    pub fn node_type(&self, type_id: &str) -> Result<TypeDescriptor, String> {
        self.catalog.get(type_id).filter(|item| !item.is_device()).cloned().ok_or_else(|| format!("No logic node type {type_id:?} is installed"))
    }

    /// The node's current run, if it has not ended.
    pub(crate) fn active_run(&self, node: &Node) -> Option<&Run> { node.run.as_deref().and_then(|id| self.run(id)).filter(|run| !run.terminal()) }

    /// What the node runs by: the start that waits for its turn, else its following, else the run it is in. On saved
    /// data what completed last stands as the configuration it came from: an edit reads "edited" until it runs again.
    fn configured<'a>(&'a self, node: &'a Node) -> Option<&'a Frozen> {
        let run = || node.run.as_deref().and_then(|id| self.run(id)).filter(|run| !run.terminal() || !self.follows_sources && run.state == "completed");
        node.pending.as_ref().map(|pending| &pending.frozen).or_else(|| node.follow.as_ref().map(|following| &following.frozen)).or_else(|| run().map(|run| &run.frozen))
    }

    /// The Task that has the board (v2 task takeover): running, or accepted and waiting to start.
    pub(crate) fn active_task(&self) -> Option<&Node> {
        self.nodes.iter().find(|node| (self.active_run(node).is_some() || node.starting())
            && self.catalog.get(&node.type_id).is_some_and(|item| item.node().node_kind == "task"))
    }

    /// v2 `_task_acquisition_nodes`: the nodes a Task may start while it has the board -- the
    /// acquisition its draft names and the processors its source comes through, and theirs.
    fn task_acquisition_nodes(&self, task: &Node, host: &dyn Host) -> BTreeSet<String> {
        let (mut allowed, mut pending) = (BTreeSet::new(), vec![task.id.clone()]);
        while let Some(id) = pending.pop() {
            let Some(node) = self.node(&id).filter(|_| allowed.insert(id.clone())) else { continue };
            let draft = self.configured(node).map_or(&node.draft, |frozen| &frozen.draft);
            pending.extend(self.acquisition(node, draft).map(|(_, chosen)| chosen).filter(|chosen| !chosen.is_empty()).map(str::to_owned));
            pending.extend(self.producer(&draft.source_signal, host).filter(|other| self.is_processor(other)).map(|other| other.id.clone()));
        }
        allowed.remove(&task.id);
        allowed
    }

    /// The field by which a node of this type names the one that takes its shots, and the one `draft` names (none: "").
    pub(crate) fn acquisition<'a>(&'a self, node: &Node, draft: &'a Draft) -> Option<(&'a fields::Field, &'a str)> {
        let descriptor = self.catalog.get(&node.type_id)?;
        let named = descriptor.node().acquisition_input.as_ref()?;
        let field = descriptor.parameters.iter().find(|field| field.name == *named).filter(|field| fields::enabled(field, &fields::effective(&descriptor.parameters, &draft.values)))?;
        Some((field, draft.values.get(named).and_then(Value::as_str).unwrap_or_default().trim()))
    }

    /// Why a node that plays for its shots would get none of its source, started by this draft: what it comes through
    /// does not run, and is not the one the run starts itself.
    fn sourceless(&self, node: &Node, draft: &Draft, host: &dyn Host) -> Option<String> {
        let (field, chosen) = self.acquisition(node, draft)?;
        let rests = |other: &&Node| other.follow.is_none() && !other.starting() && self.active_run(other).is_none_or(|run| run.state == "stopping");
        let idle: Vec<String> = self.chain(self.producer(&draft.source_signal, host), host).filter(|other| other.id != chosen).filter(rests)
            .map(|other| format!("{} does not run: {}start it first", other.name, if self.is_processor(other) { String::new() } else { format!("choose it as {}, or ", field.label) })).collect();
        (!idle.is_empty()).then(|| idle.join("; "))
    }

    /// What the strip is told outside a command (v2 ConsolePresenter._report): new notes,
    /// once; while a Task runs, "<task>: <status>" each time that status changes (v2
    /// _project_task_takeover), and once more when the Task ends (_finish_task_takeover).
    pub(crate) fn sync_console_report(&mut self, host: &dyn Host) {
        self.say_new_notes();
        let id = self.active_task().map(|task| task.id.clone()).or_else(|| self.task_said.as_ref().map(|(id, _)| id.clone()));
        let Some(node) = id.and_then(|id| self.node(&id)) else { self.task_said = None; return };
        let row = self.node_row(node, &host.signals(), host);
        let said = (node.id.clone(), format!("{}: {}", node.name, row["status"].as_str().unwrap_or("")));
        let running = self.active_run(node).is_some();
        if self.task_said.as_ref() != Some(&said) { self.console_report = (said.1.clone(), if row["state"] == "error" { "error" } else { "task" }); }
        self.task_said = running.then_some(said);
    }

    /// A run's console line (v2 _activate_candidate's "<node> started"): said when the run starts
    /// (`say`: also a removal's "is stopping"), it then follows the run -- "<node> is stopping", then
    /// "<node> completed", "stopped" or "failed: <why>" -- while it is still the line shown; a later
    /// line of anything else (a Task's status, a note, another run's) stands.
    pub(crate) fn follow_run_line(&mut self, run: &str, line: (String, &'static str), say: bool) {
        let shown = self.run_said.as_ref().is_some_and(|(said, shown)| said == run && *shown == self.console_report);
        if !say && !shown { return; }
        self.console_report = line.clone();
        self.run_said = Some((run.to_owned(), line));
    }

    pub(crate) fn say_new_notes(&mut self) {
        if self.notes == self.notes_said { return; }
        let said = std::mem::replace(&mut self.notes_said, self.notes.clone());
        if !self.notes.is_empty() { self.console_report = (self.notes.join("\n"), "warning"); }
        // Notes that are no longer true (a file read again) take their line with them.
        else if self.console_report == (said.join("\n"), "warning") { self.console_report = (String::new(), "idle"); }
    }

    fn task_gate(&self, verb: &str) -> Result<(), String> {
        match self.active_task() { Some(task) => Err(format!("{} is running; stop the task before {verb}", task.name)), None => Ok(()) }
    }

    /// The active task's published and preview signals: panels showing them keep their science.
    pub(crate) fn task_protected_signals(&self, task: &Node) -> BTreeSet<String> {
        let mut signals: BTreeSet<String> = self.node_outputs(task).into_iter().map(|(signal, _)| signal).collect();
        signals.extend(self.node_previews(task).iter().map(|preview| self.preview_signal(task, preview)));
        signals
    }

    fn preview_signal(&self, node: &Node, preview: &crate::types::Preview) -> String {
        if preview.producer.is_empty() { signal_key(&node.id, &preview.output) } else { signal_key(&format!("{}/{}", node.id, preview.producer), &preview.output) }
    }

    /// What the node previews: its draft's `declare_previews` answer (v2 NodePreviewSpec rows,
    /// whose output is a declaration), else the type's static previews.
    pub(crate) fn node_previews(&self, node: &Node) -> Vec<crate::types::Preview> {
        let declared = node.answers.get("declare_previews").and_then(|(_, answer)| answer.as_ref().ok()).and_then(Value::as_array).map(|items| items.iter()
            .filter_map(|item| {
                let mut item = item.clone();
                if let Some(name) = item["output"]["name"].as_str().map(str::to_owned) { item["output"] = json!(name); }
                serde_json::from_value::<crate::types::Preview>(item).ok()
            }).collect());
        declared.unwrap_or_else(|| self.catalog.get(&node.type_id).map(|item| item.node().previews.clone()).unwrap_or_default())
    }

    /// (signal, contract) the node publishes: the plugin's `declare_outputs` answer for this draft, else its static outputs.
    pub(crate) fn node_outputs(&self, node: &Node) -> Vec<(String, Option<String>)> {
        let declared = node.answers.get("declare_outputs").and_then(|(_, answer)| answer.as_ref().ok())
            .and_then(|answer| serde_json::from_value::<Vec<crate::types::OutputSpec>>(answer.clone()).ok());
        let outputs = declared.or_else(|| self.catalog.get(&node.type_id).map(|item| item.node().outputs.clone())).unwrap_or_default();
        outputs.into_iter().map(|output| (signal_key(&node.id, &output.name), output.contract)).collect()
    }

    /// v2 `logic_name_problem`: None when `text` may name `node` on this board.
    fn name_problem(&self, text: &str, node: &str, signals: &[SignalInfo]) -> Option<String> {
        if signals.iter().map(|signal| split_signal(&signal.name).map_or(signal.owner.as_str(), |(owner, _)| owner))
            .any(|owner| self.node(owner).is_none() && name_key(owner) == name_key(text)) {
            return Some(format!("“{text}” is a signal producer; choose another name."));
        }
        name_problem(text, node, self.nodes.iter().map(|other| (other.id.as_str(), other.name.as_str())))
    }

    fn free_node_id(&self, type_id: &str, signals: &[SignalInfo]) -> String {
        (1..).map(|n: u32| if n == 1 { type_id.to_owned() } else { format!("{type_id}{n}") })
            .find(|id| self.node(id).is_none() && self.name_problem(id, id, signals).is_none()).unwrap()
    }

    fn active_requirements<'a>(descriptor: &'a TypeDescriptor, values: &Map<String, Value>) -> Vec<&'a crate::types::DeviceRequirement> {
        let effective: Map<String, Value> = descriptor.parameters.iter()
            .map(|field| (field.name.clone(), values.get(&field.name).cloned().unwrap_or_else(|| field.default.clone()))).collect();
        descriptor.node().devices.iter().filter(|requirement| requirement.enabled_when.as_ref()
            .is_none_or(|(controller, offered)| offered.iter().any(|value| effective.get(controller).unwrap_or(&Value::Null) == value))).collect()
    }

    fn has_source(descriptor: &TypeDescriptor) -> bool { !descriptor.node().inputs.is_empty() }

    /// Ask the node's process every draft query its type answers for its current draft, for this
    /// revision and check, once the files it names are read (v2 reads them at a draft's boundaries:
    /// a change, Refresh, Start; and its plugin opening), off the turn. A read still in flight is
    /// replaced.
    fn send_queries(&mut self, id: &str) {
        let Some(node) = self.node(id) else { return };
        let (key, files) = self.draft_files(node, &node.draft.values);
        let Some(files) = files else {
            let node = self.node_mut(id).unwrap();
            node.resources.clear(); node.resource_issues.clear(); node.missing_artifacts.clear(); node.reading = None;
            return self.send_draft_queries(id, None);
        };
        let ticket = self.ticket(Ticket::DraftFiles { node: id.to_owned(), key, start: false });
        self.node_mut(id).unwrap().reading = Some(ticket);
        self.plugins.work(ticket, crate::Lane::Files, Box::new(move || Ok(files.read())));
    }

    /// Ask the draft queries (`only`: just those) again for the draft as its files were last read:
    /// a bench change, or an answer other queries are told (frames, defaults, a bundle), is no
    /// boundary of the draft. A read in flight asks every one when it lands.
    fn ask_again(&mut self, id: &str, only: Option<&[&str]>) {
        if self.node(id).is_some_and(|node| node.reading.is_none()) { self.send_draft_queries(id, only); }
    }

    /// The files a draft with `values` names (its enabled workspace resources, its artifact inputs),
    /// and what identifies that read; None when it names none.
    fn draft_files(&self, node: &Node, values: &Map<String, Value>) -> (Value, Option<workspace::DraftFiles>) {
        let Some(descriptor) = self.catalog.get(&node.type_id) else { return (Value::Null, None) };
        let effective = fields::effective(&descriptor.parameters, values);
        let resources: Vec<workspace::ResourceAsk> = descriptor.node().workspace_resources.iter().filter_map(|spec| {
            let field = descriptor.parameters.iter().find(|field| field.name == spec.field)?;
            fields::enabled(field, &effective).then(|| workspace::ResourceAsk { spec: spec.clone(),
                label: if field.label.is_empty() { field.name.clone() } else { field.label.clone() },
                selected: values.get(&spec.field).and_then(Value::as_str).unwrap_or("").to_owned() })
        }).collect();
        let artifacts: Vec<String> = descriptor.node().artifact_inputs.iter().filter_map(|spec| node.draft.artifact_inputs.get(&spec.name))
            .flat_map(artifact_paths).filter(|path| !path.is_empty()).collect();
        if resources.is_empty() && artifacts.is_empty() { return (Value::Null, None); }
        let key = json!({"resources": resources.iter().map(|ask| json!([ask.spec.field, ask.selected])).collect::<Vec<_>>(), "artifacts": artifacts});
        (key, Some(self.workspace.draft_files(resources, artifacts)))
    }

    /// The draft's files were read: for its queries (sent now), or for a Start (which goes on).
    pub(crate) fn draft_files_read(&mut self, id: &str, ticket: u64, key: Value, start: bool, result: Result<Value, String>, host: &mut dyn Host) {
        let read = result.unwrap_or_else(|error| json!({"resolved": {}, "issues": [error], "missing": []}));
        let Ok(node) = self.node_mut(id) else { return };
        if start {
            if node.start_reading != Some(ticket) { return; }
            node.start_reading = None;
            node.start_read = Some((key, read));
            return self.start_checked(id, host);
        }
        if node.reading != Some(ticket) { return; }
        node.reading = None;
        node.resources = read["resolved"].as_object().cloned().unwrap_or_default();
        node.resource_issues = read["issues"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
        node.missing_artifacts = read["missing"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
        self.send_draft_queries(id, None);
        self.start_checked(id, host);
    }

    /// Ask the draft queries (`only`: just those) for the node's current draft and the files it read.
    fn send_draft_queries(&mut self, id: &str, only: Option<&[&str]>) {
        let Some(node) = self.node(id) else { return };
        if node.instance != Instance::Open { return; }
        let Some(descriptor) = self.catalog.get(&node.type_id) else { return };
        let names: Vec<String> = descriptor.node().queries.iter().filter(|name| DRAFT_QUERIES.contains(&name.as_str()) || *name == EDITOR_FACTS).cloned().collect();
        // The facts by name; the SDK passes them to the v2 callable in its own order (PLUGIN_PROTOCOL §5).
        let stamp = node.stamp();
        let args = json!({"values": Value::Object(node.draft.values.clone()), "devices": self.device_infos(&node.draft.device_keys),
            "resources": node.resources});
        // A node's editor offers every tunable device of the bench (v2 `tunable_devices`),
        // each under the argument a run claims it by.
        let mut bench = node.draft.device_keys.clone();
        bench.extend(self.devices.iter().filter(|(key, live)| self.device_open(key) && live.working_point["tunable"] == true)
            .map(|(key, _)| (format!("{TUNABLE}{key}"), key.clone())));
        let source = self.source_frames(node);
        // The queries that read the bundle are told the bundle of the source this draft names: one
        // built for another source (an edit of it, a node just added or loaded) is built anew by the
        // host once this turn is done, and they ask then, once.
        let readers = [EDITOR_FACTS, ADMIT_SOURCE];
        let current = self.bundles.get(id).is_some_and(|bundle| bundle.members.len() == self.bundle_signals(node).len()
            && bundle.members.iter().zip(self.bundle_signals(node)).all(|((signal, member), (name, named))| *signal == named && member["name"] == name.as_str()));
        let stale = !current && names.iter().any(|name| readers.contains(&name.as_str()));
        let bundle = self.bundles.get(id).map_or_else(|| json!([]), SourceBundle::told);
        let complete = self.bundle_complete(id);
        let editor = json!({"values": args["values"], "devices": self.device_infos(&bench), "resources": args["resources"], "source": source,
            "bundle": bundle, "artifacts": self.artifact_facts(node)});
        let admit = json!({"values": args["values"], "bundle": bundle});
        let admitted = self.admitted_facts(node);
        // Each output's frames, from the frames of this node's own source (v2 describe_output_frames).
        let frames: Vec<String> = if descriptor.node().queries.iter().any(|name| name == FRAMES_QUERY) {
            self.node_outputs(node).into_iter().filter_map(|(signal, _)| split_signal(&signal).map(|(_, output)| output.to_owned())).collect()
        } else { Vec::new() };
        if stale { self.bundles.remove(id); self.bundles_stale = true; }
        // (kind, query, facts): an output's frames are a kind of their own.
        let mut questions: Vec<(String, String, Value)> = Vec::new();
        for name in names {
            if (name == ADMIT_SOURCE && !complete) || (stale && readers.contains(&name.as_str())) || only.is_some_and(|only| !only.contains(&name.as_str())) { continue; }
            let facts = match name.as_str() { EDITOR_FACTS => &editor, ADMIT_SOURCE => &admit, ADMIT => &admitted, _ => &args };
            questions.push((name.clone(), name, facts.clone()));
        }
        for output in frames.into_iter().filter(|_| only.is_none()) {
            questions.push((format!("{FRAMES_QUERY}:{output}"), FRAMES_QUERY.to_owned(),
                json!({"values": args["values"], "output_name": output, "source": source, "devices": args["devices"]})));
        }
        for (name, query, facts) in questions {
            let (states, purpose) = (self.device_states(&facts), Ticket::Query { node: id.to_owned(), name: name.clone() });
            self.ask(id, &name, Question { stamp, query, facts, states, purpose });
        }
    }

    /// Ask the node's plugin `question` as its kind `name`: now when none of that kind is in
    /// flight, else once that one lands.
    fn ask(&mut self, id: &str, name: &str, question: Question) {
        let Ok(node) = self.node_mut(id) else { return };
        let ask = node.asks.entry(name.to_owned()).or_default();
        ask.waiting = Some(question);
        if ask.flying.is_none() { self.send_waiting(id, name); }
    }

    /// Send the question that waits to be asked as `name` -- unless the answer that stands was
    /// told the same, asked since the operator's last Check, and is no failure: that answer then
    /// stands for it. It waits while the node's plugin is not open.
    fn send_waiting(&mut self, id: &str, name: &str) {
        let Some(node) = self.nodes.iter_mut().find(|node| node.id == id && node.instance == Instance::Open) else { return };
        let rechecked = node.rechecked;
        let Some(ask) = node.asks.get_mut(name) else { return };
        let Some(question) = ask.waiting.take() else { return };
        let told = ask.told.as_ref().is_some_and(|told| told.stamp.1 >= rechecked && told.same(&question));
        if let Some(answer) = node.answers.get_mut(name).filter(|(_, answer)| told && answer.is_ok()) {
            answer.0 = question.stamp;
            return;
        }
        let ticket = self.ticket(question.purpose.clone());
        self.plugins.query(&node_instance(id), ticket, &question.query, &question.facts);
        if let Ok(node) = self.node_mut(id) { node.asks.entry(name.to_owned()).or_default().flying = Some((ticket, question)); }
    }

    /// What waits to be asked of the node goes: its plugin answered a query of it (its queue
    /// moves), or a Start waits for it.
    pub(crate) fn resume_asks(&mut self, id: &str) {
        let Some(node) = self.node(id) else { return };
        let waiting: Vec<String> = node.asks.iter().filter(|(_, ask)| ask.flying.is_none() && ask.waiting.is_some()).map(|(name, _)| name.clone()).collect();
        for name in waiting { self.send_waiting(id, &name); }
    }

    /// What `admit` is told: the draft's values as they take effect (its defaults filled in), the
    /// files it read.
    fn admitted_facts(&self, node: &Node) -> Value {
        json!({"values": Value::Object(self.draft_values(node)), "resources": node.resources, "artifacts": self.artifact_facts(node)})
    }

    /// What a Start reads of draft query `name`: its newest answer when that stands for the draft
    /// as checked since check `from` (`Node::checked`), is no failure or issue a newer question of
    /// its kind supersedes, and -- `admit` -- was told the values the draft now takes effect with
    /// (the defaults it freezes); none while it is still being checked.
    fn standing<'a>(&self, node: &'a Node, name: &str, from: u64) -> Option<&'a Result<Value, String>> {
        if !node.checked(name, from) { return None; }
        let (_, answer) = node.answers.get(name)?;
        let ask = node.asks.get(name);
        let newer = ask.is_some_and(|ask| ask.flying.is_some() || ask.waiting.is_some());
        let issue = match answer { Err(_) => true, Ok(Value::Array(found)) => [ADMIT, ADMIT_SOURCE].contains(&name) && !found.is_empty(), Ok(_) => false };
        (!(newer && issue) && !(name == ADMIT && self.admitted_otherwise(node))).then_some(answer)
    }

    fn has_editor(&self, node: &Node) -> bool {
        self.catalog.get(&node.type_id).is_some_and(|item| item.node().queries.iter().any(|name| name == EDITOR_FACTS))
    }

    /// Whether the model of node `id`'s editor is still to come for its draft: what is there was made of another. (One
    /// made of this draft stands while the devices it shows are read again, as at each point of a scan.)
    pub fn editor_to_come(&self, id: &str) -> bool {
        self.node(id).is_some_and(|node| self.has_editor(node) && !matches!(node.instance, Instance::Failed(_)) && self.standing(node, EDITOR_FACTS, 0).is_none())
    }

    /// Whether `admit`'s newest answer was told other values than the draft now takes effect with.
    fn admitted_otherwise(&self, node: &Node) -> bool {
        node.asks.get(ADMIT).and_then(|ask| ask.told.as_ref()).is_some_and(|told| told.facts != self.admitted_facts(node))
    }

    /// The node's source frames `[axis_name, [labels...]]` (PLUGIN_PROTOCOL §2): what its
    /// source's producer answered for that output, else null.
    fn source_frames(&self, node: &Node) -> Value {
        let Some((producer, output)) = split_signal(&node.draft.source_signal) else { return Value::Null };
        self.node(producer).and_then(|producer| producer.answers.get(&format!("{FRAMES_QUERY}:{output}")))
            .and_then(|(_, answer)| answer.clone().ok()).unwrap_or(Value::Null)
    }

    /// The signals a node's source bundle holds, by member name: every output of the source's
    /// producer when its input takes the whole bundle (v2 `select_bundle`), else the selected one.
    fn bundle_signals(&self, node: &Node) -> Vec<(String, String)> {
        if node.draft.source_signal.is_empty() { return Vec::new(); }
        let whole = self.catalog.get(&node.type_id).and_then(|item| item.node().inputs.first()).is_some_and(|input| input.select_bundle);
        let signals: Vec<String> = match split_signal(&node.draft.source_signal).and_then(|(producer, _)| self.node(producer)).filter(|_| whole) {
            Some(producer) => self.node_outputs(producer).into_iter().map(|(signal, _)| signal).collect(),
            None => vec![node.draft.source_signal.clone()],
        };
        // A member is called what a delivery calls it: the signal's last segment, whoever makes it (a saved dataset's too).
        signals.into_iter().map(|signal| (signal.rsplit('/').next().unwrap_or(&signal).to_owned(), signal)).collect()
    }

    /// The source bundles the nodes' queries read (an editor, an admission check), each member
    /// with its schemas (v2 `input_bundle`), looked at again when a member is declared anew,
    /// first publishes or goes. Only the queries that read the bundle ask again, and only when
    /// what they would be told differs from what they were last told. A relaunch of the
    /// source's producer is no change of what the reader reads: between the old run and the new
    /// one's first event the member is absent, then has no event yet, and neither says anything
    /// of its schemas -- the reader keeps what it was told, so a relaunch with the schemas it
    /// had asks nothing of the node (nor, through its editor, of the bench's devices), and one
    /// with other schemas asks as soon as they are known.
    pub(crate) fn refresh_bundles(&mut self, host: &mut dyn Host) {
        self.bundles_stale = false;
        let signals = host.signals();
        let readers: Vec<String> = self.nodes.iter().filter(|node| self.catalog.get(&node.type_id)
            .is_some_and(|item| item.node().queries.iter().any(|name| name == EDITOR_FACTS || name == ADMIT_SOURCE))).map(|node| node.id.clone()).collect();
        for id in readers {
            let members = self.bundle_signals(self.node(&id).unwrap());
            let built = members.iter().map(|(name, signal)| {
                let seen = signals.iter().find(|info| info.name == *signal);
                format!("{name}={}", seen.map_or_else(String::new, |info| format!("{}:{}", info.generation, info.published)))
            }).collect::<Vec<_>>().join(";");
            let known = self.bundles.get(&id);
            if known.is_some_and(|known| known.built == built) { continue; }
            let members: Vec<(String, Value)> = members.iter().map(|(name, signal)| {
                // What the reader was told of this member, the same signal.
                let told = known.and_then(|known| known.members.iter().find(|(was, member)| was == signal && member["name"] == name.as_str())).map(|(_, member)| member);
                let seen = signals.iter().find(|info| info.name == *signal);
                let now = seen.and_then(|_| host.schemas(signal));
                let schema = now.as_ref().map(|(schema, _)| schema.clone()).filter(|schema| !schema.is_null())
                    .or_else(|| told.map(|member| member["schema"].clone())).unwrap_or(Value::Null);
                // An event is described once the member has published one; until then its events
                // are what the reader was told of this schema's.
                let event = match now { Some((_, event)) if seen.is_some_and(|info| info.published) => event,
                    _ => told.filter(|member| member["schema"] == schema).map_or(Value::Null, |member| member["event_schema"].clone()) };
                (signal.clone(), json!({"name": name, "schema": schema, "event_schema": event}))
            }).collect();
            let same = known.is_some_and(|known| known.members.iter().map(|(_, member)| member).eq(members.iter().map(|(_, member)| member)));
            self.bundles.insert(id.clone(), SourceBundle { built, members });
            if !same { self.ask_again(&id, Some(&[EDITOR_FACTS, ADMIT_SOURCE])); }
        }
    }

    /// A draft named a source its bundle was not built for: build it now and ask its readers.
    pub(crate) fn refresh_stale_bundles(&mut self, host: &mut dyn Host) {
        if self.bundles_stale { self.refresh_bundles(host); }
    }

    /// The files the draft names (`artifacts`): its artifact inputs as written, and each
    /// path as the workspace resolves it, so an editor can read what a file is.
    fn artifact_facts(&self, node: &Node) -> Value {
        let mut resolved = Map::new();
        for path in node.draft.artifact_inputs.values().flat_map(artifact_paths).filter(|path| !path.is_empty()) {
            let shown = self.workspace.resolve(&path).display().to_string();
            resolved.insert(path, json!(shown));
        }
        json!({"inputs": node.draft.artifact_inputs, "resolved": resolved})
    }

    /// Every member of the node's source bundle has a schema.
    fn bundle_complete(&self, id: &str) -> bool {
        self.bundles.get(id).is_some_and(|bundle| !bundle.members.is_empty() && bundle.members.iter().all(|(_, member)| !member["schema"].is_null()))
    }

    /// An open device says what it now states of itself (`Event::Facts`): kept with its working point, and
    /// every draft that names devices is checked again when it differs from what was known. A change of
    /// who holds it (`held_by`: another client of a board's own pulse server; null: this application)
    /// is the Device Manager's line as well.
    pub(crate) fn device_facts(&mut self, instance: &str, facts: Value, host: &mut dyn Host) {
        let Some(live) = self.devices.get_mut(instance) else { return };
        if !live.working_point.is_object() || live.working_point["facts"] == facts { return; }
        let held_by = (live.working_point["facts"]["held_by"] != facts["held_by"]).then(|| facts["held_by"].as_str().map(str::to_owned));
        live.working_point["facts"] = facts;
        if let Some(held_by) = held_by {
            let role = live.entry.role.clone();
            self.report = match held_by { Some(holder) => (format!("{role}: held by {holder}"), "warning"), None => (format!("{role}: held here again"), "task") };
        }
        self.bench_changed(host);
    }

    /// The bench changed (a device opened, failed, closed, its facts, or an Apply): every draft
    /// query reads the devices' facts (`device_infos`: what the device a node names reads and
    /// tunes; an editor also every tunable device of the bench). A node that names one, and every
    /// node with an editor, checks its draft again: the same draft, a new check. An answer given
    /// before the change (a camera not yet open when a layout loaded) does not stand after it; a
    /// query the change tells nothing new is not asked again. Then each Start waiting for its check
    /// goes, or says why it cannot: the bench as it is now may have completed it.
    pub(crate) fn bench_changed(&mut self, host: &mut dyn Host) {
        let asking: Vec<String> = self.nodes.iter().filter(|node| !node.draft.device_keys.values().all(String::is_empty)
            || self.has_editor(node)).map(|node| node.id.clone()).collect();
        for id in asking {
            if let Ok(node) = self.node_mut(&id) { node.check += 1; }
            self.ask_again(&id, None);
        }
        let waiting: Vec<String> = self.nodes.iter().filter(|node| node.start_after_check.is_some()).map(|node| node.id.clone()).collect();
        for node in waiting { self.start_checked(&node, host); }
    }

    /// The devices the draft itself names (`resolve_device_claims`: a scan's device
    /// axes), each claimed for its named fields and passed as its own argument.
    fn named_claims(node: &Node) -> Vec<Claim> {
        let Some((_, Ok(Value::Object(named)))) = node.answers.get("resolve_device_claims") else { return Vec::new() };
        named.iter().filter_map(|(argument, claim)| claim["instance"].as_str().map(|device| Claim { argument: argument.clone(), device: device.to_owned(),
            protected: Some(claim["fields"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect()), exclusive: false })).collect()
    }

    /// The draft as it takes effect: the node's own defaults in its empty and derived fields
    /// (v2 `_defaults_from_resources`, the `resolve_defaults` answer for this draft) and the
    /// switches the chosen devices cannot do off.
    pub(crate) fn draft_values(&self, node: &Node) -> Map<String, Value> {
        let mut values = node.draft.values.clone();
        self.node_defaults(node, &mut values);
        self.unavailable_switches_off(node, &mut values);
        values
    }

    fn node_defaults(&self, node: &Node, values: &mut Map<String, Value>) {
        let Some((_, Ok(Value::Object(offered)))) = node.answers.get("resolve_defaults") else { return };
        let Some(descriptor) = self.catalog.get(&node.type_id) else { return };
        let effective = fields::effective(&descriptor.parameters, values);
        for (name, value) in offered {
            let Some(field) = descriptor.parameters.iter().find(|field| &field.name == name) else { continue };
            let empty = match values.get(name) { None | Some(Value::Null) => true, Some(Value::String(text)) => text.trim().is_empty(), _ => false };
            // A field the draft holds (its enabled_when off) shows what the node says it is then
            // (Frames per cycle, the trigger lane's count); the operator's typed value stays in the draft.
            if field.derived || empty || !fields::enabled(field, &effective) { values.insert(name.clone(), value.clone()); }
        }
    }

    /// v2: a switch the chosen device cannot do has one neutral effective value, off; the raw
    /// draft keeps the operator's choice, so a capable device brings it back.
    fn unavailable_switches_off(&self, node: &Node, values: &mut Map<String, Value>) {
        let Some((_, Ok(Value::Object(unavailable)))) = node.answers.get("resolve_field_availability") else { return };
        let Some(descriptor) = self.catalog.get(&node.type_id) else { return };
        for field in descriptor.parameters.iter().filter(|field| field.kind == "bool" && unavailable.contains_key(&field.name)) {
            values.insert(field.name.clone(), Value::Bool(false));
        }
    }

    /// The state of each device a question's facts name (its `devices`).
    fn device_states(&self, facts: &Value) -> BTreeMap<String, crate::apparatus::LiveState> {
        facts["devices"].as_object().into_iter().flatten().filter_map(|(_, info)| info["instance"].as_str())
            .filter_map(|key| self.devices.get(key).map(|live| (key.to_owned(), live.state))).collect()
    }

    /// Selected devices as the plugin's device proxies are described.
    fn device_infos(&self, keys: &BTreeMap<String, String>) -> Value {
        // `tunable`: the proxy reads and tunes its knobs (the SDK's tunable quartet);
        // `reads`: the read-only methods the device implements (its own unit conversions);
        // `units`: the spelling the operator keeps for a field (its scan port's unit, its recorded unit).
        Value::Object(keys.iter().filter_map(|(argument, key)| self.devices.get(key).map(|live| {
            let kind = self.live_type(live);
            (argument.clone(), json!({"instance": key, "role": self.device_role(key), "type_id": kind.map_or(live.entry.type_id.as_str(), |item| item.type_id.as_str()),
                "capabilities": kind.map(|item| item.capabilities.clone()).unwrap_or_default(),
                "tunable": live.working_point["tunable"] == true, "reads": live.working_point["reads"].clone(), "units": live.entry.units,
                "facts": live.working_point["facts"].clone()}))
        })).collect())
    }

    /// The node's plugin answered a question (its code's answer: a failure of its code is one too).
    pub(crate) fn query_answered(&mut self, id: &str, ticket: u64, name: &str, result: Result<Value, String>, host: &mut dyn Host) {
        let mut changed = None;
        if let Ok(node) = self.node_mut(id) {
            let rechecked = node.rechecked;
            let ask = node.asks.entry(name.to_owned()).or_default();
            if let Some((_, asked)) = ask.flying.take_if(|(flying, _)| *flying == ticket) {
                // The newest answer, for the draft and check it was asked for; for what was asked since
                // too, when that was told the same and it is no failure.
                let stands = match ask.waiting.take() {
                    Some(waiting) if result.is_ok() && waiting.same(&asked) && asked.stamp.1 >= rechecked => waiting.stamp,
                    waiting => { ask.waiting = waiting; asked.stamp }
                };
                // A failure a newer question supersedes is not kept: the answer that stood is drawn,
                // being checked, until the newer one lands.
                if result.is_ok() || ask.waiting.is_none() {
                    ask.told = Some(asked);
                    let previous = node.answers.insert(name.to_owned(), (stands, result.clone()));
                    let differs = previous.as_ref().is_none_or(|(_, answer)| *answer != result);
                    // Its readers are told the frames, not the check: the same frames under a new one tell them nothing.
                    changed = name.strip_prefix(FRAMES_QUERY).and_then(|rest| rest.strip_prefix(':')).filter(|_| differs).map(|output| signal_key(id, output));
                }
            }
        }
        // New frames of an output: the nodes reading it ask again with their new source.
        if let Some(signal) = changed {
            let readers: Vec<String> = self.nodes.iter().filter(|node| node.draft.source_signal == signal).map(|node| node.id.clone()).collect();
            for reader in readers { self.ask_again(&reader, None); }
        }
        self.readmit(id);
        self.start_checked(id, host);
    }

    /// `admit` is asked again when what it was last told is not what the draft now takes effect
    /// with -- an answer filled in defaults, or switched off what a device cannot do -- and none of
    /// it is in flight or waiting: after any answer, and when a Start waits.
    fn readmit(&mut self, id: &str) {
        let Some(node) = self.node(id) else { return };
        let idle = node.asks.get(ADMIT).is_some_and(|ask| ask.flying.is_none() && ask.waiting.is_none());
        if idle && self.admitted_otherwise(node) { self.ask_again(id, Some(&[ADMIT])); }
    }

    /// A question (a draft query, a region's) its plugin's code did not answer -- refused or expired
    /// before it ran, timed out, its channel lost: no answer, and the one that stood stands. It waits
    /// to be asked again: once the node's plugin answers a query of it, a Start waits for it, or its
    /// instance opens.
    pub(crate) fn query_unanswered(&mut self, id: &str, ticket: u64) {
        let Ok(node) = self.node_mut(id) else { return };
        let Some(ask) = node.asks.values_mut().find(|ask| ask.flying.as_ref().is_some_and(|(flying, _)| *flying == ticket)) else { return };
        let asked = ask.flying.take().map(|(_, asked)| asked);
        if ask.waiting.is_none() { ask.waiting = asked; }
    }

    /// A Start that waited for the draft check: now it starts, or reports why not.
    fn start_checked(&mut self, id: &str, host: &mut dyn Host) {
        let Some(node) = self.node(id) else { return };
        let Some((origin, acquisition, from)) = node.start_after_check.clone() else { return };
        if self.admission(node, Some(from), host).waits() { return; }
        if let Ok(node) = self.node_mut(id) { node.start_after_check = None; node.error = None; }
        let parent = acquisition.clone();
        if let Err(error) = self.start_from(id, None, &origin, acquisition, (from, true), host) {
            if let Ok(node) = self.node_mut(id) { node.error.get_or_insert_with(|| error.clone()); }
            self.not_started(id, parent, &error);
        }
    }

    /// The start of `id` came to nothing: the run that asked for it, if one did, is told which node did not start, and why.
    fn not_started(&mut self, id: &str, acquisition: Option<(String, u64, String)>, why: &str) {
        let Some((parent, ticket, _)) = acquisition else { return };
        let error = format!("{} did not start: {why}", self.node(id).map_or(id, |node| &node.name));
        self.plugins.acquired(&parent, ticket, Err(error));
    }

    pub(crate) fn add_node(&mut self, params: &Value, host: &mut dyn Host) -> Result<Value, String> {
        self.task_gate("adding a node")?;
        let type_id = text(params, "type_id")?;
        let descriptor = self.node_type(type_id)?;
        let signals = host.signals();
        let id = match params["node_id"].as_str() {
            Some(id) => {
                let id = id.trim().to_owned();
                if let Some(node) = self.node(&id) { return Err(format!("{id} is already used by node {}", node.name)); }
                if let Some(problem) = self.name_problem(&id, &id, &signals) { return Err(problem); }
                id
            }
            None => self.free_node_id(type_id, &signals),
        };
        let name = name_text(params["name"].as_str().unwrap_or(&id));
        let name = if name.is_empty() { id.clone() } else { name };
        if let Some(problem) = self.name_problem(&name, &id, &signals) { return Err(problem); }
        let supplied = params["values"].as_object().cloned().unwrap_or_default();
        let (values, _) = fields::project_values(&descriptor.parameters, &supplied, false)?;
        let mut device_keys: BTreeMap<String, String> = params["device_keys"].as_object().map(|keys| keys.iter()
            .map(|(argument, key)| (argument.clone(), key.as_str().unwrap_or("").to_owned())).collect()).unwrap_or_default();
        for requirement in Self::active_requirements(&descriptor, &values) {
            if !device_keys.contains_key(&requirement.argument) {
                let first = self.device_options(&requirement.capability).into_iter().next().map(|(key, _)| key).unwrap_or_default();
                device_keys.insert(requirement.argument.clone(), first);
            }
        }
        let draft = Draft { values, source_signal: params["source_signal"].as_str().unwrap_or("").trim().to_owned(), device_keys,
            artifact_inputs: params["artifact_inputs"].as_object().cloned().unwrap_or_default() };
        self.plugins.open(&node_instance(&id), type_id, &json!({}), &json!({}));
        self.nodes.push(Node::new(id.clone(), name, type_id.to_owned(), draft, params["auto_preview"].as_bool().unwrap_or(true), Some(&descriptor)));
        self.board.dirty = true;
        let _ = host;
        Ok(json!({"node": id}))
    }

    pub(crate) fn rename_node(&mut self, id: &str, name: &str, signals: &[SignalInfo]) -> Result<Value, String> {
        let name = name_text(name);
        let name = if name.is_empty() { id.to_owned() } else { name };
        self.node(id).ok_or_else(|| format!("No logic node {id:?}"))?;
        if let Some(problem) = self.name_problem(&name, id, signals) { return Err(problem); }
        self.node_mut(id)?.name = name.clone();
        self.plugins.rename(&node_instance(id), &name);
        self.board.dirty = true;
        Ok(json!({"node": id, "name": name}))
    }

    pub(crate) fn edit_node(&mut self, params: &Value, host: &mut dyn Host) -> Result<Value, String> {
        let _ = host;
        self.edit_draft(params)
    }

    fn edit_draft(&mut self, params: &Value) -> Result<Value, String> {
        let id = text(params, "node")?;
        self.task_gate("changing a logic draft")?;
        let node = self.node(id).ok_or_else(|| format!("No logic node {id:?}"))?;
        if let Some(expected) = params["expected_draft_revision"].as_u64().filter(|expected| *expected != node.revision) {
            return Err(format!("{} changed (draft revision {} is not {expected}); read it again", node.name, node.revision));
        }
        let descriptor = self.node_type(&node.type_id)?;
        let mut draft = node.draft.clone();
        if let Some(patch) = params["values"].as_object() {
            let mut merged = draft.values.clone();
            merged.extend(patch.clone());
            draft.values = fields::project_values(&descriptor.parameters, &merged, false)?.0;
        }
        if let Some(source) = params["source_signal"].as_str() {
            let source = source.trim();
            if !source.is_empty() && !Self::has_source(&descriptor) { return Err(format!("{} has no dataset input", descriptor.label())); }
            if self.node_outputs(node).iter().any(|(signal, _)| signal == source) { return Err("A node cannot read its own output".into()); }
            draft.source_signal = source.to_owned();
        }
        if let Some(keys) = params["device_keys"].as_object() {
            for (argument, key) in keys {
                if !descriptor.node().devices.iter().any(|requirement| &requirement.argument == argument) {
                    return Err(format!("{} has no device input {argument:?}", descriptor.label()));
                }
                draft.device_keys.insert(argument.clone(), key.as_str().ok_or("device keys are text")?.to_owned());
            }
        }
        if let Some(patch) = params["artifact_inputs"].as_object() {
            for (name, value) in patch {
                let Some(spec) = descriptor.node().artifact_inputs.iter().find(|spec| &spec.name == name) else {
                    return Err(format!("{} has no artifact input {name:?}", descriptor.label()));
                };
                let valid = if spec.frame_claims { value.as_array().is_some_and(|claims| claims.iter().all(|claim| claim["path"].is_string() && claim["frames"].is_array())) }
                    else { value.is_string() };
                if !valid { return Err(format!("{}: {}", spec.label, if spec.frame_claims { "a list of {path, frames}" } else { "a path" })); }
                draft.artifact_inputs.insert(name.clone(), value.clone());
            }
        }
        // A requirement the edit turned on takes the first compatible device, as at Add.
        for requirement in Self::active_requirements(&descriptor, &draft.values) {
            if draft.device_keys.get(&requirement.argument).is_none_or(String::is_empty) {
                if let Some((first, _)) = self.device_options(&requirement.capability).into_iter().next() {
                    draft.device_keys.insert(requirement.argument.clone(), first);
                }
            }
        }
        let auto_preview = params["auto_preview"].as_bool();
        let node = self.node_mut(id)?;
        let changed = draft != node.draft;
        let moved = changed_fields(&node.draft.values, &draft.values);
        if let Some(flag) = auto_preview { node.auto_preview = flag; }
        if changed {
            node.draft = draft;
            node.revision += 1;
            node.error = None;
        }
        let revision = node.revision;
        if changed {
            self.release_selections(id, &moved);
            self.send_queries(id);
        }
        if changed || auto_preview.is_some() { self.board.dirty = true; }
        Ok(json!({"node": id, "draft_revision": revision, "draft_revision_before": revision - u64::from(changed)}))
    }

    /// v2 `_commit_logic_draft`: a field whose value changes is no longer a region's to
    /// give back -- the edit is the operator's, and the value it leaves is the node's own
    /// from then on (a region's own write puts back the value kept from before it right
    /// after, `selection_patched`; a region's removal is its own restore).
    fn release_selections(&mut self, id: &str, fields: &[String]) {
        self.selection_restore.retain(|(node, field), _| node != id || !fields.contains(field));
    }

    /// v2 `_route_exact_panel_selection`: a region committed on a panel showing a node's
    /// output asks that node what it sets in its draft (`selection_patch`, for the kinds of
    /// region its type maps); `None` gives back what this panel's region set (v2
    /// `_restore_producer_draft`). A running Task's panel keeps its science. Whether a
    /// draft changed now.
    ///
    /// The draft it is asked about is the one the region was drawn over: each field this
    /// panel's region set reads as it held before (what removing the region gives back),
    /// so moving or resizing the region narrows that again rather than its own last
    /// narrowing.
    pub fn panel_selection(&mut self, panel: &str, signal: &str, selection: Option<&Value>, context: &Value) -> bool {
        if self.routed_selections.get(panel) == selection { return false; }
        let Some(selection) = selection else {
            self.routed_selections.remove(panel);
            return self.restore_producer_draft(panel);
        };
        self.routed_selections.insert(panel.to_owned(), selection.clone());
        if self.panel_frozen(panel, signal).is_some() { return false; }
        let Some(node) = split_signal(signal).and_then(|(producer, _)| self.node(producer)).filter(|node| node.instance == Instance::Open) else { return false };
        let kinds = (selection["plot_kind"].as_str().unwrap_or(""), selection["selector_kind"].as_str().unwrap_or(""));
        let mapped = self.catalog.get(&node.type_id).is_some_and(|item| item.node().selection_mappings.iter()
            .any(|mapping| (mapping.plot_kind.as_str(), mapping.selector_kind.as_str()) == kinds));
        if !mapped { return false; }
        let mut drawn_over = node.draft.values.clone();
        for ((owned, field), (owner, before)) in &self.selection_restore {
            if owned == &node.id && owner == panel { drawn_over.insert(field.clone(), before.clone()); }
        }
        let (id, stamp, facts) = (node.id.clone(), node.stamp(), json!({"selection": selection, "draft": Value::Object(drawn_over), "context": context}));
        let (states, purpose) = (self.device_states(&facts), Ticket::Selection { node: id.clone(), panel: panel.to_owned(), selection: selection.clone() });
        self.ask(&id, SELECTION, Question { stamp, query: SELECTION.to_owned(), facts, states, purpose });
        false
    }

    /// The producer's answer: the draft fields the region sets, each remembered with
    /// what it held before any region wrote it (kept through every later region write and
    /// every run start; the region that wrote it last owns it). A region that has
    /// changed or gone since it asked sets nothing, nor one asked about a draft edited since,
    /// nor one another region was asked after: the region asked next is asked now.
    pub(crate) fn selection_patched(&mut self, id: &str, ticket: u64, panel: &str, selection: &Value, result: Result<Value, String>) {
        let Ok(node) = self.node_mut(id) else { return };
        let revision = node.revision;
        let Some(ask) = node.asks.get_mut(SELECTION) else { return };
        let Some((_, asked)) = ask.flying.take_if(|(flying, _)| *flying == ticket) else { return };
        let current = ask.waiting.is_none() && asked.stamp.0 == revision;
        if !current || self.routed_selections.get(panel) != Some(selection) { return; }
        let patch = match result {
            Ok(Value::Object(patch)) => patch,
            // The region names nothing this producer can be set from.
            Ok(_) => return,
            Err(error) => { self.console_report = (format!("{panel}: {error}"), "warning"); return; }
        };
        let Some(node) = self.node(id) else { return };
        let before: Vec<(String, Value)> = patch.keys().map(|name| (name.clone(), self.selection_restore.get(&(id.to_owned(), name.clone()))
            .map_or_else(|| node.draft.values.get(name).cloned().unwrap_or(Value::Null), |(_, value)| value.clone()))).collect();
        match self.edit_draft(&json!({"node": id, "values": patch})) {
            Ok(_) => for (name, value) in before { self.selection_restore.insert((id.to_owned(), name), (panel.to_owned(), value)); },
            Err(error) => self.console_report = (error, "warning"),
        }
    }

    /// Give back the draft fields still owned by this panel's region.
    pub(crate) fn restore_producer_draft(&mut self, panel: &str) -> bool {
        let mut owned: BTreeMap<String, Map<String, Value>> = BTreeMap::new();
        for ((node, field), (owner, value)) in &self.selection_restore {
            if owner == panel { owned.entry(node.clone()).or_default().insert(field.clone(), value.clone()); }
        }
        let mut changed = false;
        for (node, values) in owned {
            if self.edit_draft(&json!({"node": node, "values": values})).is_ok() {
                changed = true;
                for field in values.keys() { self.selection_restore.remove(&(node.clone(), field.clone())); }
            }
        }
        changed
    }

    pub(crate) fn check_node(&mut self, id: &str, host: &mut dyn Host) -> Result<Value, String> {
        self.reopen_failed(id);
        let node = self.node_mut(id)?;
        // The operator's Check: every query is asked again, and nothing asked before stands for it.
        node.check += 1;
        node.rechecked = node.check;
        node.error = None;
        self.send_queries(id);
        Ok(json!({"node": id, "issues": self.admission(self.node(id).unwrap(), None, host).issues}))
    }

    pub(crate) fn revert_node(&mut self, id: &str, _host: &mut dyn Host) -> Result<Value, String> {
        self.task_gate("changing a logic draft")?;
        let node = self.node(id).ok_or_else(|| format!("No logic node {id:?}"))?;
        let running = self.configured(node).map(|frozen| frozen.draft.clone())
            .ok_or_else(|| format!("{} is not running; there is no running configuration to return to", node.name))?;
        let node = self.node_mut(id)?;
        let before = node.revision;
        if node.draft != running {
            let moved = changed_fields(&node.draft.values, &running.values);
            node.draft = running;
            node.revision += 1;
            node.error = None;
            self.release_selections(id, &moved);
            self.send_queries(id);
        }
        Ok(json!({"node": id, "draft_revision": self.node(id).map(|node| node.revision), "draft_revision_before": before}))
    }

    /// Why the node's plugin answers nothing yet, or never will.
    fn unopened(node: &Node) -> Option<String> {
        match &node.instance {
            Instance::Failed(error) => Some(format!("{} could not start its plugin: {error}", node.name)),
            Instance::Opening => Some(format!("{} is starting its plugin", node.name)),
            Instance::Open => None,
        }
    }

    /// Whether the draft can start, as the page reads it (the newest answers, checked at this check),
    /// or as a Start does (`start`: its click's check; the answers `standing` since).
    pub(crate) fn admission(&self, node: &Node, start: Option<u64>, host: &dyn Host) -> Admission {
        let Some(descriptor) = self.catalog.get(&node.type_id) else {
            return Admission { issues: vec![format!("{} is not installed", node.type_id)], ..Admission::default() };
        };
        let spec = descriptor.node();
        let Admission { mut checking, mut opening, mut issues } = Admission::default();
        // The devices it needs, each opening, or what is wrong with it; and the ones it names itself.
        let mut unmet = Vec::new();
        for requirement in Self::active_requirements(descriptor, &node.draft.values) {
            let options = self.device_options(&requirement.capability);
            let key = node.draft.device_keys.get(&requirement.argument).map(String::as_str).unwrap_or("");
            let coming = self.devices.iter().find(|(id, live)| (key.is_empty() || key == id.as_str()) && self.device_coming(id)
                && self.catalog.get(&live.entry.type_id).is_some_and(|item| item.capabilities.contains(&requirement.capability)));
            if let Some((id, _)) = coming.filter(|_| !options.iter().any(|(open, _)| open == key)) {
                opening.push(format!("{} is still opening", self.device_role(id)));
            } else if options.is_empty() {
                unmet.push(format!("{} needs a {} and this apparatus has none open", descriptor.label(), requirement.capability));
            } else if !options.iter().any(|(id, _)| id == key) {
                let roles: Vec<&str> = options.iter().map(|(_, role)| role.as_str()).collect();
                unmet.push(if key.is_empty() { format!("{} must be chosen: one of {}", requirement.argument, roles.join(", ")) }
                    else { format!("{} is not an open {}; choose one of {}", self.device_role(key), requirement.capability, roles.join(", ")) });
            }
        }
        let (coming, closed): (Vec<Claim>, Vec<Claim>) = Self::named_claims(node).into_iter().filter(|claim| !self.device_open(&claim.device))
            .partition(|claim| self.device_coming(&claim.device));
        opening.extend(coming.iter().map(|claim| format!("{} is still opening", self.device_role(&claim.device))));
        if node.instance == Instance::Opening { checking.extend(Self::unopened(node)); } else { issues.extend(Self::unopened(node)); }
        if node.reading.is_some() || node.start_reading.is_some() { checking.push("Reading the files the draft names…".into()); }
        issues.extend(node.resource_issues.iter().cloned());
        // Its plugin answers for the devices as they are, and is asked again once they are open: until then nothing it
        // answered, could not answer or has yet to fill in is held against the draft.
        let open = opening.is_empty();
        if open { issues.extend(fields::completeness_issue(&descriptor.parameters, &self.draft_values(node))); }
        let answer = |name: &str| match start { _ if !open => None, None => node.answers.get(name).map(|(_, answer)| answer), Some(from) => self.standing(node, name, from) };
        let outstanding = spec.queries.iter().filter(|name| DRAFT_QUERIES.contains(&name.as_str()))
            .filter(|name| name.as_str() != ADMIT_SOURCE || self.bundle_complete(&node.id))
            .any(|name| match start { None => !node.checked(name, node.check), Some(_) => answer(name).is_none() });
        // What the variables cannot compute from what the source published (v2: draft issues).
        if let Some(Ok(Value::Array(found))) = answer(ADMIT_SOURCE).filter(|_| self.bundle_complete(&node.id)) {
            issues.extend(found.iter().filter_map(Value::as_str).map(str::to_owned));
        }
        if let Some(Ok(Value::Array(found))) = answer(ADMIT) { issues.extend(found.iter().filter_map(Value::as_str).map(str::to_owned)); }
        // A draft query its plugin could not answer is the draft's issue (v2 raised it where it finalized the draft).
        for name in DRAFT_QUERIES { if let Some(Err(error)) = answer(name) { issues.push(format!("{name}: {error}")); } }
        if outstanding && node.instance == Instance::Open { checking.push("Checking the draft…".into()); }
        // v2: an acquisition the draft names (its field enabled) must be a measurement that
        // reports what the node waits for; none named is the node running without one.
        let effective = fields::effective(&descriptor.parameters, &node.draft.values);
        let acquisition = spec.acquisition_input.as_ref().filter(|field| descriptor.parameters.iter()
            .find(|item| &item.name == *field).is_none_or(|item| fields::enabled(item, &effective)));
        if let Some(field) = acquisition.filter(|field| node.draft.values.get(*field).and_then(Value::as_str).is_some_and(|chosen| !chosen.trim().is_empty())) {
            let chosen = node.draft.values.get(field).and_then(Value::as_str).unwrap_or("");
            let wanted = spec.acquisition_completion.as_deref().unwrap_or("ready");
            let ok = self.node(chosen).filter(|other| other.id != node.id).and_then(|other| self.catalog.get(&other.type_id))
                .is_some_and(|other| other.node().node_kind == "measurement" && (wanted == "terminal" || other.node().reports_ready));
            if !ok {
                let label = descriptor.parameters.iter().find(|item| &item.name == field).map(|item| item.label.clone()).unwrap_or_else(|| field.clone());
                issues.push(format!("{label} must name a measurement node that {}", if wanted == "terminal" { "finishes" } else { "reports ready" }));
            }
        }
        issues.append(&mut unmet);
        // v2: what the device cannot do refuses a value only when the draft asks for it; an
        // unavailable switch is simply off (draft_values), not an issue.
        if let Some(Ok(Value::Object(unavailable))) = answer("resolve_field_availability") {
            let effective = self.draft_values(node);
            for (name, reason) in unavailable {
                let value = effective.get(name).cloned().unwrap_or(Value::Null);
                if !matches!(value, Value::Null | Value::Bool(false)) && value != json!("") {
                    issues.push(reason.as_str().unwrap_or("not available with this device").to_owned());
                }
            }
        }
        issues.extend(closed.iter().map(|claim| format!("{} is not an open device", self.device_role(&claim.device))));
        // v2: a published device is handed over; no Logic here uses it until Remote is off.
        let used: Vec<String> = Self::active_requirements(descriptor, &node.draft.values).iter()
            .filter_map(|requirement| node.draft.device_keys.get(&requirement.argument).cloned())
            .chain(Self::named_claims(node).iter().map(|claim| claim.device.clone())).collect();
        for device in used.iter().filter(|device| self.device_published(device)) {
            let issue = format!("{} is published on the bench fabric; withdraw Remote to use it here", self.device_role(device));
            if !issues.contains(&issue) { issues.push(issue); }
        }
        // A disconnected device stays the draft's choice; nothing starts on it until it is reconnected.
        for (device, why) in used.iter().filter_map(|device| Some((device, self.device_lost(device)?))) {
            let issue = format!("{} is disconnected ({why}); Reconnect it in the Device Manager", self.device_role(device));
            if !issues.contains(&issue) { issues.push(issue); }
        }
        if let Some(input) = source_input(spec, &effective) {
            let label = source_words(input);
            let source = node.draft.source_signal.as_str();
            if source.is_empty() { issues.push(format!("{label} must be selected")); }
            else if self.chain(self.producer(source, host), host).any(|other| other.id == node.id) {
                issues.push(format!("{} is made from {}'s own output", self.signal_label(source), node.name));
            }
            else if let Some(wanted) = &input.contract {
                let declared = self.nodes.iter().flat_map(|other| self.node_outputs(other)).find(|(signal, _)| signal == source).and_then(|(_, contract)| contract);
                if declared.as_ref().is_some_and(|contract| contract != wanted) {
                    issues.push(format!("{source} is not declared as {wanted} Dataset"));
                }
            }
        }
        issues.extend(self.artifact_issues(node, &node.missing_artifacts));
        Admission { checking, opening, issues }
    }

    /// What the draft's artifact inputs lack: one not chosen, or a file `missing` (as read) names.
    fn artifact_issues(&self, node: &Node, missing: &[String]) -> Vec<String> {
        let Some(descriptor) = self.catalog.get(&node.type_id) else { return Vec::new() };
        let mut issues = Vec::new();
        for spec in &descriptor.node().artifact_inputs {
            let paths = node.draft.artifact_inputs.get(&spec.name).map(artifact_paths).unwrap_or_default();
            let label = if spec.label.is_empty() { &spec.name } else { &spec.label };
            if paths.is_empty() && spec.required.unwrap_or(true) { issues.push(format!("{label} must be selected")); }
            for path in paths.iter().filter(|path| path.is_empty() || missing.contains(path)) {
                issues.push(if path.is_empty() { format!("{label} must be selected") } else { format!("{label}: {path} does not exist") });
            }
        }
        issues
    }

    fn source_published<'a>(&self, signals: &'a [SignalInfo], source: &str) -> Option<&'a SignalInfo> {
        signals.iter().find(|signal| signal.name == source && signal.published)
    }

    pub(crate) fn claims_on(&self, device: &str) -> Vec<ClaimView> {
        self.nodes.iter().filter_map(|node| self.active_run(node).map(|run| (node, run)))
            .flat_map(|(node, run)| run.claims.iter().filter(|claim| claim.device == device)
                .map(|claim| ClaimView { node: node.id.clone(), node_name: node.name.clone(), run: run.id.clone(), protected: claim.protected.clone(),
                                         exclusive: claim.exclusive }))
            .collect()
    }

    pub(crate) fn claiming_nodes(&self, device: &str) -> Vec<String> {
        let mut nodes: Vec<String> = self.claims_on(device).into_iter().map(|claim| claim.node).collect();
        nodes.dedup();
        nodes
    }

    /// The nodes a start with `claims` must stop and wait for (v2 `_conflict`): those whose
    /// run claims exclusively a device this start also takes exclusively.
    fn conflicting_nodes(&self, claims: &[Claim]) -> BTreeSet<String> {
        claims.iter().filter(|claim| claim.exclusive).flat_map(|claim| self.claims_on(&claim.device))
            .filter(|held| held.exclusive).map(|held| held.node).collect()
    }

    /// Who uses a device now: the one question every admission that touches a device asks.
    pub(crate) fn device_use(&self, device: &str) -> DeviceUse {
        let outside = self.device_users.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).get(device).cloned();
        DeviceUse { runs: self.claims_on(device), outside }
    }

    /// v2 DeviceUseBusy: a claimed device driven outside the workbench refuses the start.
    fn outside_use(&self, claims: &[Claim]) -> Option<String> {
        let mut users: Vec<String> = Vec::new();
        for user in claims.iter().filter_map(|claim| self.device_use(&claim.device).outside) { if !users.contains(&user) { users.push(user); } }
        (!users.is_empty()).then(|| in_use(&users))
    }

    /// Start, or Restart a running node (its run stops first).
    /// `acquisition`: a parent run asks for this node, which then starts with
    /// its running configuration (or its draft) and answers the parent.
    pub(crate) fn start_node(&mut self, id: &str, expected: Option<u64>, origin: &str, acquisition: Option<(String, u64, String)>,
                             host: &mut dyn Host) -> Result<Value, String> {
        let from = self.node(id).map_or(0, |node| node.check);
        self.start_from(id, expected, origin, acquisition, (from, false), host)
    }

    /// A Start on the draft as checked since check `from` (its click's); `goes_on`: it was accepted then, and waited for that.
    fn start_from(&mut self, id: &str, expected: Option<u64>, origin: &str, acquisition: Option<(String, u64, String)>, (from, goes_on): (u64, bool),
                  host: &mut dyn Host) -> Result<Value, String> {
        let node = self.node(id).ok_or_else(|| format!("No logic node {id:?}"))?;
        if node.removing { return Err(format!("{} is being removed", node.name)); }
        // A processor started before the Task takes nothing of the Task's, which waits for it if it is of its chain (`awaited`).
        let before = goes_on && self.is_processor(node);
        if let Some(task) = self.active_task().filter(|task| task.id != id && !before) {
            // v2 _task_acquisition_nodes: while a Task runs, only its own acquisition chain starts, and only for it.
            if acquisition.is_none() || !self.task_acquisition_nodes(task, host).contains(id) {
                return Err(format!("{} is running; stop the task before starting another node", task.name));
            }
        }
        if let Some(expected) = expected.filter(|expected| *expected != node.revision) {
            return Err(format!("{} changed (draft revision {} is not {expected}); read it again", node.name, node.revision));
        }
        let reopened = self.reopen_failed(id);
        // Why the last Start was refused says nothing of this one.
        self.node_mut(id)?.error = None;
        let node = self.node(id).unwrap();
        let running = acquisition.as_ref().and(self.configured(node)).cloned();
        if running.is_none() || reopened {
            let admission = self.admission(node, Some(from), host);
            // Nothing is wrong with it so far, and not everything is in yet: it starts once it is.
            if admission.issues.is_empty() && admission.waits() {
                self.cancel_start(id, "superseded by another Start");
                self.node_mut(id)?.start_after_check = Some((origin.to_owned(), acquisition, from));
                // A Start is a boundary, as a Check is: what waits to be asked goes.
                self.resume_asks(id);
                self.readmit(id);
                return Ok(json!({"node": id, "phase": "checking"}));
            }
            if let Some(first) = admission.issues.first() {
                let error = format!("Draft: {first}");
                self.node_mut(id)?.error = Some(first.clone());
                return Err(error);
            }
        }
        let node = self.node(id).unwrap();
        if let Some(error) = self.sourceless(node, running.as_ref().map_or(&node.draft, |frozen| &frozen.draft), host) { self.node_mut(id)?.error = Some(error.clone()); return Err(error); }
        let frozen = if let Some(running) = running { running } else {
            let values = self.draft_values(node);
            // Start is a boundary at which named files are read again: off the turn, the Start
            // waiting for them as it waits for the draft's check.
            let (key, files) = self.draft_files(node, &values);
            let read = match (files, self.node_mut(id)?.start_read.take()) {
                (None, _) => json!({"resolved": {}, "issues": [], "missing": []}),
                (Some(_), Some((read_key, read))) if read_key == key => read,
                (Some(files), _) => {
                    self.cancel_start(id, "superseded by another Start");
                    let ticket = self.ticket(Ticket::DraftFiles { node: id.to_owned(), key, start: true });
                    let node = self.node_mut(id)?;
                    node.start_reading = Some(ticket);
                    node.start_after_check = Some((origin.to_owned(), acquisition, from));
                    self.plugins.work(ticket, crate::Lane::Files, Box::new(move || Ok(files.read())));
                    return Ok(json!({"node": id, "phase": "checking"}));
                }
            };
            let node = self.node(id).unwrap();
            let missing: Vec<String> = read["missing"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect();
            let issues: Vec<String> = read["issues"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned)
                .chain(self.artifact_issues(node, &missing)).collect();
            if let Some(issue) = issues.first() { self.node_mut(id)?.error = Some(issue.clone()); return Err(issue.clone()); }
            let resolved = read["resolved"].as_object().cloned().unwrap_or_default();
            Frozen { draft: node.draft.clone(), values, named: Self::named_claims(node), resolved,
                outputs: self.node_outputs(node).into_iter().filter_map(|(signal, _)| split_signal(&signal).map(|(_, output)| (output.to_owned(), signal.clone()))).collect(),
                previews: self.node_previews(node) }
        };
        let claims = self.frozen_claims(&self.node(id).unwrap().type_id, &frozen);
        if let Some(error) = self.outside_use(&claims) { self.node_mut(id)?.error = Some(error.clone()); return Err(error); }
        self.prepare_start(id, frozen, origin.to_owned(), acquisition)?;
        Ok(json!({"node": id, "phase": "preparing"}))
    }

    fn prepare_start(&mut self, id: &str, frozen: Frozen, origin: String, acquisition: Option<(String, u64, String)>) -> Result<(), String> {
        let spec = self.run_spec(id, &frozen, &origin)?;
        self.cancel_start(id, "superseded by another Start");
        let mut resources: Map<String, Value> = spec.artifacts.iter().chain(&spec.resources).map(|(key, value)| (key.clone(), value.clone())).collect();
        resources.extend(spec.devices.iter().map(|(argument, key)| (format!("{argument}_key"), json!(key))));
        let params = json!({"values": spec.values, "devices": self.device_infos(&spec.devices), "resources": resources,
            "source_signal": (!spec.source_signal.is_empty()).then_some(spec.source_signal)});
        let ticket = self.ticket(Ticket::Prepare { node: id.to_owned(), frozen, origin, acquisition });
        self.node_mut(id)?.preparing = Some(ticket);
        self.plugins.query(&node_instance(id), ticket, "prepare_run", &params);
        Ok(())
    }

    pub(crate) fn prepared(&mut self, id: &str, ticket: u64, frozen: Frozen, origin: String, acquisition: Option<(String, u64, String)>, result: Result<Value, String>, host: &dyn Host) {
        let token = result.as_ref().ok().and_then(|result| result["prepared"].as_str()).map(str::to_owned);
        let current = self.node(id).is_some_and(|node| node.preparing == Some(ticket));
        let owner_active = acquisition.as_ref().is_none_or(|(parent, _, _)| self.run(parent).is_some_and(|run| !run.terminal() && run.state != "stopping"));
        if !current || !owner_active {
            if let Some(token) = token { self.discard_prepared(id, &token); }
            if current { self.node_mut(id).unwrap().preparing = None; }
            self.not_started(id, acquisition, "its start was cancelled");
            return;
        }
        self.node_mut(id).unwrap().preparing = None;
        let token = match result.and_then(|_| token.ok_or_else(|| "the plugin did not return a prepared run".into())) {
            Ok(token) => token,
            Err(error) => { self.not_started(id, acquisition, &error); self.node_mut(id).unwrap().error = Some(error); return; }
        };
        let claims = self.frozen_claims(&self.node(id).unwrap().type_id, &frozen);
        if let Some(error) = self.outside_use(&claims) {
            self.discard_prepared(id, &token); self.not_started(id, acquisition, &error);
            self.node_mut(id).unwrap().error = Some(error); return;
        }
        self.cancel_start(id, "superseded by another Start");
        let by = acquisition.as_ref().map(|(parent, ..)| parent.clone());
        // Its own run makes way for its restart, and no other begins as it was; another's for the devices this start takes.
        let mut holders = self.conflicting_nodes(&claims);
        holders.remove(id);
        self.unfollow(id);
        self.stop_run_of(id, RESTARTED, by.as_deref(), host);
        for holder in holders { self.stop_run_of(&holder, "another start needs its devices", by.as_deref(), host); }
        let node = self.node_mut(id).unwrap();
        node.error = None;
        node.pending = Some(PendingStart { frozen, origin, acquisition, prepared: Some(token) });
    }

    pub(crate) fn is_processor(&self, node: &Node) -> bool { self.catalog.get(&node.type_id).is_some_and(|item| item.node().node_kind == "processor") }

    /// The node follows its source from now on: the plugin host runs it on each run of that, and says so (`run_followed`).
    fn follow_source(&mut self, id: &str, pending: PendingStart) -> Result<(), String> {
        let spec = self.run_spec(id, &pending.frozen, &pending.origin)?;
        let order = self.plugins.follow(&RunSpec { prepared: pending.prepared, ..spec.clone() })?;
        self.node_mut(id)?.follow = Some(Following { order, spec, frozen: pending.frozen });
        Ok(())
    }

    /// The signal a node reads: by the Start under way, else as it runs or is drafted.
    pub(crate) fn source<'a>(&'a self, node: &'a Node) -> &'a str {
        let starting = node.preparing.and_then(|ticket| self.tickets.get(&ticket)).and_then(|ticket| match ticket { Ticket::Prepare { frozen, .. } => Some(&frozen.draft), _ => None });
        &starting.or_else(|| self.configured(node).filter(|_| node.start_after_check.is_none()).map(|frozen| &frozen.draft)).unwrap_or(&node.draft).source_signal
    }

    /// The node that comes from.
    fn reads(&self, node: &Node, host: &dyn Host) -> Option<&Node> { self.producer(self.source(node), host) }

    /// This node, the one it reads if it is a processor, and so on up to the first that is none.
    fn chain<'a>(&'a self, from: Option<&'a Node>, host: &dyn Host) -> impl Iterator<Item = &'a Node> {
        std::iter::successors(from, move |node| self.is_processor(node).then(|| self.reads(node, host)).flatten()).take(self.nodes.len())
    }

    /// The processors the node's run waits for, so that none misses what it is started for: those being started that
    /// follow what the node publishes, through other processors too, and, of a node that is none itself, those its own
    /// source comes through. On saved data, where a run is of what stands, those its source comes through, until they are done
    /// (and what a panel makes of theirs is: `unsettled`). Of nodes that come to read each other, by a panel between them
    /// given another signal, none is before another.
    fn awaited(&self, id: &str, host: &dyn Host) -> Vec<&Node> {
        let reads = |from: &Node, to: &Node| self.chain(self.reads(from, host), host).any(|node| node.id == to.id);
        let through = |from: &Node, to: &Node| reads(from, to) && !reads(to, from);
        let Some(node) = self.node(id) else { return Vec::new() };
        self.nodes.iter().filter(|other| other.id != id && self.is_processor(other)).filter(|other| {
            if !self.follows_sources { return (other.starting() || self.active_run(other).is_some()) && through(node, other); }
            other.starting() && (through(other, node) || !self.is_processor(node) && through(node, other))
        }).collect()
    }

    /// The source a node starting on saved data waits for yet: a region's or a fit's result is made again after what it is of.
    fn unsettled<'a>(&'a self, node: &'a Node, host: &dyn Host) -> Option<&'a str> {
        let source = self.configured(node).map_or(&node.draft, |frozen| &frozen.draft).source_signal.as_str();
        (!self.follows_sources && !host.settled(source)).then_some(source)
    }

    /// The node follows its source no more; the run it is in, if any, is asked to stop.
    fn unfollow(&mut self, id: &str) {
        if self.node_mut(id).is_ok_and(|node| node.follow.take().is_some()) { self.plugins.unfollow(&node_instance(id)); }
    }

    fn discard_prepared(&mut self, id: &str, prepared: &str) {
        let ticket = self.ticket(Ticket::Discard);
        self.plugins.call(&node_instance(id), ticket, "run.discard", &json!({"prepared": prepared}));
    }

    pub(crate) fn cancel_device_starts(&mut self, id: &str, reason: &str) {
        let candidates: Vec<String> = self.nodes.iter().filter(|node| {
            let frozen = node.preparing.and_then(|ticket| self.tickets.get(&ticket)).and_then(|ticket| match ticket {
                Ticket::Prepare { frozen, .. } => Some(frozen), _ => None,
            }).or_else(|| node.pending.as_ref().map(|pending| &pending.frozen));
            frozen.is_some_and(|frozen| frozen.draft.device_keys.values().any(|key| key == id) || frozen.named.iter().any(|claim| claim.device == id))
                || (node.start_after_check.is_some() && node.draft.device_keys.values().any(|key| key == id))
        }).map(|node| node.id.clone()).collect();
        for node in candidates { self.cancel_start(&node, reason); }
    }

    /// The node's start that is still waiting is over, for `reason`; the run that asked for it is told which did not start.
    pub(crate) fn cancel_start(&mut self, id: &str, reason: &str) {
        let Ok(node) = self.node_mut(id) else { return };
        (node.start_reading, node.start_read) = (None, None);
        let checking = node.start_after_check.take().and_then(|(_, acquisition, _)| acquisition);
        let preparing = node.preparing.take(); let pending = node.pending.take();
        let preparing = preparing.and_then(|ticket| match self.tickets.get_mut(&ticket) { Some(Ticket::Prepare { acquisition, .. }) => acquisition.take(), _ => None });
        for acquisition in checking.into_iter().chain(preparing).chain(pending.as_ref().and_then(|pending| pending.acquisition.clone())) {
            self.not_started(id, Some(acquisition), reason);
        }
        if let Some(token) = pending.and_then(|pending| pending.prepared) { self.discard_prepared(id, &token); }
    }

    fn stop_acquisitions(&mut self, parent: &str, reason: &str, host: &dyn Host) {
        let pending: Vec<String> = self.nodes.iter().filter(|node|
            node.start_after_check.as_ref().and_then(|(_, a, _)| a.as_ref()).is_some_and(|(owner, ..)| owner == parent)
            || node.pending.as_ref().and_then(|p| p.acquisition.as_ref()).is_some_and(|(owner, ..)| owner == parent)
            || node.preparing.and_then(|ticket| self.tickets.get(&ticket)).is_some_and(|ticket| matches!(ticket, Ticket::Prepare { acquisition: Some((owner, ..)), .. } if owner == parent)))
            .map(|node| node.id.clone()).collect();
        for id in pending { self.cancel_start(&id, reason); }
        let children = self.run(parent).map(|run| run.children.clone()).unwrap_or_default();
        for child in children {
            let node = self.run(&child).filter(|run| !run.terminal()).map(|run| run.node.clone());
            if let Some(node) = node.filter(|node| self.node(node).and_then(|node| node.run.as_deref()) == Some(child.as_str())) { self.stop_run_of(&node, reason, Some(parent), host); }
        }
    }

    /// Start every pending node whose devices and own last run are free, once the processors it goes with are in place
    /// (`awaited`): looked at after each event and command, and again when one has started, which another may wait for.
    pub(crate) fn launch_pending(&mut self, host: &mut dyn Host) {
        while self.nodes.iter().filter(|node| node.pending.is_some()).map(|node| node.id.clone()).collect::<Vec<_>>().iter().any(|id| self.launch_waiting(id, host)) {}
    }

    /// Whether the node's pending start is over: it has started, or was refused.
    fn launch_waiting(&mut self, id: &str, host: &mut dyn Host) -> bool {
        let node = self.node(id).unwrap();
        let follows = self.follows_sources && self.is_processor(node);
        // The plugin host begins a processor's next run once its last has ended.
        if !follows && self.active_run(node).is_some() || !self.awaited(id, host).is_empty() || self.unsettled(node, host).is_some() { return false; }
        let pending = node.pending.as_ref().unwrap();
        if pending.acquisition.as_ref().is_some_and(|(parent, ..)| self.run(parent).is_none_or(|run| run.terminal() || run.state == "stopping")) {
            self.cancel_start(id, "the acquisition parent ended"); return true;
        }
        let claims = self.frozen_claims(&node.type_id, &pending.frozen);
        if let Some(error) = self.outside_use(&claims) {
            self.cancel_start(id, &error);
            self.node_mut(id).unwrap().error = Some(error);
            return true;
        }
        if !self.conflicting_nodes(&claims).is_empty() || claims.iter().any(|claim| !self.device_open(&claim.device)) {
            let refused = claims.iter().any(|claim| !self.device_open(&claim.device) && self.claiming_nodes(&claim.device).is_empty());
            if refused {
                let missing: Vec<&str> = claims.iter().filter(|claim| !self.device_open(&claim.device)).map(|claim| claim.device.as_str()).collect();
                let error = format!("{} is not open", missing.join(", "));
                self.cancel_start(id, &error);
                self.node_mut(id).unwrap().error = Some(error);
            }
            return refused;
        }
        let pending = self.node_mut(id).unwrap().pending.take().unwrap();
        let parent = pending.acquisition.clone();
        let token = pending.prepared.clone();
        let started = if follows { self.follow_source(id, pending) } else { self.launch(id, claims, pending, host) };
        match started {
            Ok(()) => self.node_mut(id).unwrap().begun += 1,
            Err(error) => {
                if let Some(token) = token { self.discard_prepared(id, &token); }
                self.not_started(id, parent, &error);
                self.node_mut(id).unwrap().error = Some(error);
            }
        }
        true
    }

    fn run_spec(&self, id: &str, frozen: &Frozen, origin: &str) -> Result<RunSpec, String> {
        let node = self.node(id).ok_or("the node was removed")?;
        let descriptor = self.node_type(&node.type_id)?;
        let draft = &frozen.draft;
        let authored = frozen.values.clone();
        let claims = self.frozen_claims(&node.type_id, frozen);
        let effective: Map<String, Value> = descriptor.parameters.iter()
            .map(|field| (field.name.clone(), authored.get(&field.name).cloned().unwrap_or_else(|| field.default.clone()))).collect();
        // Start is a boundary at which named files are read again.
        let resolved = frozen.resolved.clone();
        let resources: Map<String, Value> = descriptor.node().workspace_resources.iter().filter_map(|spec| resolved.get(&spec.field)
            .map(|value| (if spec.argument.is_empty() { spec.field.clone() } else { spec.argument.clone() }, value.clone()))).collect();
        // A folder named relatively is under the workspace (v2 projects it as root/<text>).
        let values: Map<String, Value> = descriptor.parameters.iter().filter(|field| fields::enabled(field, &effective))
            .map(|field| (field.name.clone(), match (field.kind.as_str(), &effective[&field.name]) {
                ("folder", Value::String(path)) if !path.trim().is_empty() => json!(self.workspace.resolve(path.trim())),
                (_, value) => value.clone(),
            })).collect();
        let mut devices: BTreeMap<String, String> = claims.iter().map(|claim| (claim.argument.clone(), claim.device.clone())).collect();
        let shared: BTreeSet<String> = claims.iter().filter(|claim| !claim.exclusive).map(|claim| claim.argument.clone()).collect();
        // A device the run only reads is its argument without a claim, while it is open.
        let reads: BTreeSet<String> = Self::active_requirements(&descriptor, &frozen.values).into_iter().filter(|requirement| requirement.reads_only)
            .filter_map(|requirement| draft.device_keys.get(&requirement.argument).filter(|key| self.device_open(key))
                .map(|key| { devices.insert(requirement.argument.clone(), key.clone()); requirement.argument.clone() })).collect();
        let artifacts: Map<String, Value> = descriptor.node().artifact_inputs.iter().filter_map(|spec| draft.artifact_inputs.get(&spec.name)
            .map(|value| (spec.name.clone(), match value {
                Value::String(path) => json!(self.workspace.resolve(path)),
                Value::Array(claims) => Value::Array(claims.iter().map(|claim| json!({"path": self.workspace.resolve(claim["path"].as_str().unwrap_or("")),
                    "frames": claim["frames"]})).collect()),
                other => other.clone(),
            }))).collect();
        let outputs = frozen.outputs.clone();
        Ok(RunSpec { node_name: node.name.clone(), run: String::new(), node_id: id.to_owned(), instance: node_instance(id), type_id: node.type_id.clone(),
            values, source_signal: draft.source_signal.clone(), device_labels: devices.values().map(|key| (key.clone(), self.device_role(key).to_owned())).collect(),
            device_units: devices.values().map(|key| (key.clone(), self.device_units(key))).filter(|(_, units)| !units.is_empty()).collect(),
            devices, shared, reads, artifacts, resources, folder: None, outputs, origin: origin.to_owned(), prepared: None, record_devices: self.takes_bench(&node.type_id) })
    }

    fn frozen_claims(&self, type_id: &str, frozen: &Frozen) -> Vec<Claim> {
        let Some(descriptor) = self.catalog.get(type_id) else { return Vec::new() };
        let mut claims: Vec<Claim> = Self::active_requirements(descriptor, &frozen.values).into_iter().filter(|requirement| !requirement.reads_only).filter_map(|requirement| {
            frozen.draft.device_keys.get(&requirement.argument).filter(|key| !key.is_empty())
                .map(|key| Claim { argument: requirement.argument.clone(), device: key.clone(), protected: requirement.protected_fields.clone(), exclusive: true })
        }).collect();
        claims.extend(frozen.named.clone());
        claims
    }

    /// Start the node's accepted configuration: its run's row, then its plugin.
    fn launch(&mut self, id: &str, claims: Vec<Claim>, pending: PendingStart, host: &mut dyn Host) -> Result<(), String> {
        let node = self.node(id).unwrap();
        let descriptor = self.node_type(&node.type_id)?;
        let task = descriptor.node().node_kind == "task";
        let frozen = pending.frozen;
        let mut spec = self.run_spec(id, &frozen, &pending.origin)?;
        let values = spec.values.clone();
        let artifacts = spec.artifacts.clone();
        let resolved = frozen.resolved.clone();
        let started_at = workspace::utc_now();
        let input = json!({"authored": values, "source_signal": frozen.draft.source_signal,
            "devices": claims.iter().map(|claim| (claim.argument.clone(), json!({"instance_id": claim.device,
                "capability": descriptor.node().devices.iter().find(|requirement| requirement.argument == claim.argument).map(|requirement| requirement.capability.clone())})))
                .collect::<Map<String, Value>>(),
            "artifacts": artifacts, "resources": resolved});
        // A Task's run directory and its start.json are made by the start, off the owner turn
        // (`Event::RunDirectory` names it); its `run_id` is that directory's name.
        let folder = task.then(|| workspace::RunFolder { parent: self.workspace.today(), stem: node.type_id.clone(),
            record: json!({"schema": "zlc.task-start", "task": {"api_name": node.type_id, "instance_id": id}, "input": input, "started_at": started_at})});
        let signals = host.signals();
        let preview_baseline = frozen.previews.iter().map(|preview| {
            let signal = self.preview_signal(node, preview);
            let generation = signals.iter().find(|item| item.name == signal).map(|item| item.generation.clone());
            (signal, generation)
        }).collect();
        spec.folder = folder;
        spec.prepared = pending.prepared;
        self.run_begins(&mut spec, frozen, claims, preview_baseline, pending.acquisition, started_at, None)?;
        self.plugins.start(&spec);
        Ok(())
    }

    /// The plugin host began a run of a node that follows its source: it is the node's as one started here is. One
    /// of an order that stands no more was asked to stop, and is no run of this board.
    pub(crate) fn run_followed(&mut self, instance: &str, order: u64, hosted: &str, of: Seen) {
        let Some(node) = instance.strip_prefix(NODE_INSTANCE).and_then(|id| self.node(id)) else { return };
        let Some(Following { mut spec, frozen, .. }) = node.follow.clone().filter(|following| following.order == order) else { return };
        let claims = self.frozen_claims(&node.type_id, &frozen);
        // What its previews' signals may show already is of the runs before it.
        let before = self.runs.iter().rev().filter(|run| run.node == node.id).find_map(|run| run.generation.clone());
        let baseline = frozen.previews.iter().map(|preview| (self.preview_signal(node, preview), before.clone())).collect();
        let id = node.id.clone();
        let begun = self.run_begins(&mut spec, frozen, claims, baseline, None, workspace::utc_now(), Some(of));
        if begun.is_ok() { self.plugins.adopt(&spec.run, instance, hosted); self.run_started(&spec.run); }
        self.node_mut(&id).unwrap().error = begun.err();
    }

    /// A run of the node begins, `spec.run` its new id: its row, its line on the strip and its journal entry.
    /// `baseline`: the generation each preview's signal had before it. `of`: the run of its source it goes through, where
    /// its node follows that since its last Start; without, it is what a Start comes to.
    fn run_begins(&mut self, spec: &mut RunSpec, frozen: Frozen, claims: Vec<Claim>, baseline: BTreeMap<String, Option<String>>,
                  acquisition: Option<(String, u64, String)>, started_at: String, of: Option<Seen>) -> Result<(), String> {
        let id = spec.node_id.clone();
        let start = self.node(&id).map_or(0, |node| node.begun) + u64::from(of.is_none());
        let sequence = self.run_sequences.get(&id).copied().unwrap_or(0).checked_add(1).ok_or("run sequence exhausted")?;
        spec.run = format!("{id}#{sequence}");
        let snapshot_owner = acquisition.as_ref().filter(|(_, _, completion)| completion == "ready")
            .and_then(|(parent, _, _)| self.run(parent)).map(|parent| parent.snapshot_owner.clone()).unwrap_or_else(|| spec.run.clone());
        if let Some((parent, _, _)) = &acquisition { if let Some(parent) = self.run_mut(parent) { parent.children.push(spec.run.clone()); } }
        let parent = acquisition.as_ref().map(|(parent, _, completion)| json!([parent, completion]));
        self.run_sequences.insert(id.clone(), sequence);
        self.runs.push(Run { id: spec.run.clone(), node: id.clone(), start, of, state: "starting".into(), ready: false,
            started_at, ended_at: None, progress: None, request: None, directory: None, artifacts: Vec::new(), generation: None, stop_reason: None,
            source_lost: None, error: None, claims, frozen, start_record: spec.folder.as_ref().map(|folder| folder.record.clone()),
            previewed: BTreeSet::new(), preview_baseline: baseline, preview_panels: Vec::new(),
            acquisition, children: Vec::new(), snapshot_owner, bench: None, record: None });
        self.trim_runs();
        // A run starting with what a region wrote leaves the value kept for that region as it
        // is (`selection_restore`): removing the region still gives back the node's own value.
        let node = self.node_mut(&id)?;
        node.run = Some(spec.run.clone());
        // v2 _activate_candidate: said when a run starts, however it was asked for (Start, a
        // run of the source it follows, a task's acquisition).
        let started = (format!("{} started", node.name), "task");
        self.follow_run_line(&spec.run, started, true);
        // The configuration this run plays, beside the id every later line names it by.
        zlc_core::journal::note_with("workbench", "launch", || json!({"run": spec.run, "node": id, "type": spec.type_id, "origin": spec.origin,
            "source_signal": spec.source_signal, "values": spec.values, "devices": spec.devices, "artifacts": spec.artifacts,
            "acquisition_parent": parent}));
        Ok(())
    }

    fn trim_runs(&mut self) {
        let finished: Vec<usize> = self.runs.iter().enumerate().filter(|(_, run)| run.terminal()).map(|(index, _)| index).collect();
        let excess = finished.len().saturating_sub(50);
        for index in finished.into_iter().take(excess).rev() {
            let id = self.runs[index].id.clone();
            if self.nodes.iter().all(|node| node.run.as_deref() != Some(id.as_str())) { self.runs.remove(index); }
        }
    }

    /// Stop the node's run for `reason`, asked for by the run `by` (a parent's acquisition) or
    /// none, and the acquisitions it started: each is told first, then what any of them waits for here ends.
    /// The runs reading its outputs lose their source run with it, and are told why.
    fn stop_run_of(&mut self, id: &str, reason: &str, by: Option<&str>, host: &dyn Host) {
        let Some(node) = self.node(id) else { return };
        let name = node.name.clone();
        let Some(run) = self.active_run(node).map(|run| run.id.clone()) else { return };
        let run = self.run_mut(&run).unwrap();
        run.state = "stopping".into();
        let stopped = run.stop_reason.get_or_insert_with(|| reason.to_owned()).clone();
        let cause = format!("{name} was stopped because {stopped}");
        let acquisition = run.acquisition.take();
        // The operator's request it waits on is cancelled with it (v2: Stop wakes the wait).
        let request = run.request.take().and_then(|request| request["request"].as_str().map(str::to_owned));
        let (node, id) = (id, run.id.clone());
        // Every Stop is sent (v2 cancelled the host each time): one asked again is never a no-op.
        self.plugins.stop(&id);
        self.follow_run_line(&id, (format!("{name} is stopping"), "task"), false);
        self.sources_lost(node, &SourceLost { cause, by: by.map(str::to_owned) }, host);
        self.stop_acquisitions(&id, reason, host);
        self.cancel_bench(&id);
        if let Some((parent, ticket, _)) = acquisition { self.plugins.acquired(&parent, ticket, Err("the acquisition was stopped".into())); }
        if let Some(request) = request { self.plugins.answer(&id, &request, None); }
    }

    /// The running consumers of what comes from `producer` lose their source run: each keeps the
    /// first cause it is told, unless it asked for that end itself.
    fn sources_lost(&mut self, producer: &str, lost: &SourceLost, host: &dyn Host) {
        let consumers: Vec<String> = self.runs.iter().filter(|run| !run.terminal() && run.node != producer && lost.by.as_deref() != Some(run.id.as_str())
            && self.producer(&run.frozen.draft.source_signal, host).is_some_and(|node| node.id == producer)).map(|run| run.id.clone()).collect();
        for run in consumers { if let Some(run) = self.run_mut(&run) { run.source_lost.get_or_insert_with(|| lost.clone()); } }
    }

    /// A run asks the operator. One asked after its Stop is answered as stopped and never
    /// shown (v2: Stop wakes the wait, and a request made after it does not wait).
    pub(crate) fn run_requested(&mut self, id: &str, request: Value) {
        let Some(run) = self.run_mut(id) else { return };
        if run.state != "stopping" && !run.terminal() { run.request = Some(request); return; }
        if let Some(name) = request["request"].as_str() { self.plugins.answer(id, name, None); }
    }

    /// Stop: following, a waiting start and the run itself end. Never refused.
    pub(crate) fn stop_node(&mut self, id: &str, host: &mut dyn Host) -> Result<Value, String> {
        self.node_mut(id)?;
        self.unfollow(id);
        self.cancel_start(id, "the operator pressed Stop");
        self.stop_run_of(id, "the operator pressed Stop", None, host);
        let active = self.node(id).and_then(|node| self.active_run(node)).is_some();
        Ok(json!({"node": id, "stopping": active}))
    }

    pub(crate) fn remove_node(&mut self, id: &str, host: &mut dyn Host) -> Result<Value, String> {
        self.task_gate("removing a node")?;
        self.stop_node(id, host)?;
        let active = self.node(id).and_then(|node| self.active_run(node)).map(|run| run.id.clone());
        if let Some(run) = &active {
            let node = self.node_mut(id)?;
            node.removing = true;
            let stopping = (format!("{} is stopping", node.name), "task");
            self.follow_run_line(run, stopping, true);
        } else { self.retire_node(id); }
        Ok(json!({"node": id, "removed": active.is_none()}))
    }

    fn retire_node(&mut self, id: &str) {
        self.tickets.retain(|_, ticket| !matches!(ticket, Ticket::Query { node, .. } | Ticket::Selection { node, .. } if node == id));
        if let Some(node) = self.node(id) { self.console_report = (format!("removed {}", node.name), "task"); }
        self.nodes.retain(|node| node.id != id);
        self.selection_restore.retain(|(node, _), _| node != id);
        self.plugins.close(&node_instance(id));
        self.board.dirty = true;
    }

    /// `operator`: the answer comes from the window (a client's and a run's do not).
    pub(crate) fn answer_request(&mut self, id: &str, request: &str, response: &Value, operator: bool, host: &dyn Host) -> Result<Value, String> {
        let node = self.node(id).ok_or_else(|| format!("No logic node {id:?}"))?;
        let run = self.active_run(node).ok_or_else(|| format!("{} is not running", node.name))?;
        let current = run.request.as_ref().and_then(|current| current["request"].as_str()).unwrap_or("");
        if current != request { return Err(format!("{request} is not {}'s current request{}", node.name,
            if current.is_empty() { String::new() } else { format!(" ({current} is)") })); }
        let response = (!response.is_null()).then_some(response);
        // v2: a physical setting only a hand makes is confirmed by the operator; anyone may cancel it (the run's Stop).
        if response.is_some() && !operator && run.request.as_ref().is_some_and(|current| current["kind"] == MANUAL_AXIS) {
            return Err("Physical manual-axis requests cannot be answered here; the operator answers them at the window".into());
        }
        let run_id = run.id.clone();
        if response.is_some_and(|response| !response.is_object()) { return Err("A response is an object of the request's fields, or null to cancel".into()); }
        // A cancel stops the run first, as v2's Stop woke the wait with the stop already set.
        if response.is_none() { self.stop_run_of(id, "the operator cancelled the request", None, host); }
        self.plugins.answer(&run_id, request, response);
        if let Some(run) = self.run_mut(&run_id) { run.request = None; }
        Ok(json!({"node": id, "request": request}))
    }

    pub(crate) fn estimate_node(&mut self, id: &str, request: u64) -> Result<(), String> {
        let node = self.node(id).ok_or_else(|| format!("No logic node {id:?}"))?;
        let answers = self.catalog.get(&node.type_id).is_some_and(|item| item.node().queries.iter().any(|name| name == "estimate_run"));
        if let Some(reason) = if answers { Self::unopened(node) } else { Some(format!("{} gives no estimate", node.name)) } {
            self.replies.push((request, Ok(json!({"status": "unknown", "reason": reason}))));
            return Ok(());
        }
        let args = json!({"values": self.draft_values(node), "devices": self.device_infos(&node.draft.device_keys), "resources": node.resources});
        let ticket = self.ticket(Ticket::Estimate { node: id.to_owned(), request });
        self.plugins.query(&node_instance(id), ticket, "estimate_run", &args);
        Ok(())
    }

    /// A plugin instance opened: a node's (named `node/<id>`) or a device's. One lost since it answered has failed
    /// already, and stays so until it is opened again.
    pub(crate) fn instance_opened(&mut self, instance: &str, working_point: Value, host: &mut dyn Host) {
        if let Some(id) = instance.strip_prefix(NODE_INSTANCE) {
            if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id && node.instance == Instance::Opening) {
                node.instance = Instance::Open;
                // Nothing is asked of an instance just opened: what was in flight was the last one's.
                for ask in node.asks.values_mut() { ask.flying = None; }
                self.tickets.retain(|_, ticket| !matches!(ticket, Ticket::Query { node, .. } | Ticket::Selection { node, .. } if node == id));
                self.send_queries(id);
                self.start_checked(id, host);
            }
        } else if self.device_opened(instance, working_point) {
            self.default_device_keys(instance);
            // Starts that waited for this device go now.
            self.bench_changed(host);
        }
    }

    /// A device just opened: drafts that have no device yet for a requirement
    /// it provides take it (as a draft added after it opened would).
    fn default_device_keys(&mut self, device: &str) {
        let mut changed = Vec::new();
        for index in 0..self.nodes.len() {
            let Some(descriptor) = self.catalog.get(&self.nodes[index].type_id).cloned() else { continue };
            for requirement in Self::active_requirements(&descriptor, &self.nodes[index].draft.values) {
                let empty = self.nodes[index].draft.device_keys.get(&requirement.argument).is_none_or(String::is_empty);
                if empty && self.capability_of(device, &requirement.capability) {
                    let node = &mut self.nodes[index];
                    node.draft.device_keys.insert(requirement.argument.clone(), device.to_owned());
                    node.revision += 1;
                    changed.push(node.id.clone());
                }
            }
        }
        for id in changed { self.send_queries(&id); }
    }

    /// An instance is lost, or did not open. A run it was in ends as any run does (`run_finished`), told after this.
    pub(crate) fn instance_failed(&mut self, instance: &str, error: String, host: &mut dyn Host) {
        let Some(id) = instance.strip_prefix(NODE_INSTANCE) else {
            let reason = format!("{} failed", self.device_role(instance));
            if self.device_failed(instance, error) {
                self.cancel_device_starts(instance, &reason);
                for node in self.claiming_nodes(instance) { self.stop_run_of(&node, &reason, None, host); }
                self.close_released();
                // A Start that waited for this device now says why it cannot.
                self.bench_changed(host);
            }
            return;
        };
        self.cancel_start(id, &error);
        let was = self.node_mut(id).ok().map(|node| (std::mem::replace(&mut node.instance, Instance::Failed(error.clone())), node.follow.is_some()));
        match was {
            // Lost while it follows its source: it goes on with that once it is open again.
            Some((Instance::Open, true)) => { self.reopen_failed(id); }
            // It does not open: there is nothing to follow with.
            Some((_, true)) => { self.unfollow(id); if let Ok(node) = self.node_mut(id) { node.error = Some(error); } }
            _ => {}
        }
    }

    /// Its plugin process was ended to release another instance that did not answer: it fails as a
    /// lost one does (its Starts are refused), then opens again as it was opened -- a device row as it
    /// stood open, a node as its Start would open it.
    pub(crate) fn instance_displaced(&mut self, instance: &str, error: String, host: &mut dyn Host) {
        self.instance_failed(instance, error, host);
        match instance.strip_prefix(NODE_INSTANCE) {
            Some(id) => { self.reopen_failed(id); }
            None => if self.reopen_displaced(instance) { self.bench_changed(host); },
        }
    }

    /// An open device's instrument stopped answering. Nothing is closed: a start that needs it is refused
    /// until it is reconnected, and a run on it that asks it for something is told, by the call that fails.
    pub(crate) fn instance_disconnected(&mut self, instance: &str, call: &str, error: &str) {
        if self.device_disconnected(instance, call, error) { self.cancel_device_starts(instance, "a required device is disconnected"); }
    }

    /// It is connected again: Device Control shows what it is set to now, and what was asked of it
    /// meanwhile is asked again.
    pub(crate) fn instance_reconnected(&mut self, instance: &str, changed: &[String], host: &mut dyn Host) {
        if !self.device_reconnected(instance, changed) { return; }
        if self.devices.get(instance).is_some_and(|live| live.fields.is_some()) { let _ = self.read_device(instance, None, false, Reread::No, None); }
        self.bench_changed(host);
    }

    pub(crate) fn instance_closed(&mut self, instance: &str, error: Option<String>, host: &mut dyn Host) {
        match instance.strip_prefix(NODE_INSTANCE) {
            Some(id) => if let (Ok(node), Some(error)) = (self.node_mut(id), error) { node.instance = Instance::Failed(error); },
            None => if self.device_closed(instance, error) { self.bench_changed(host); },
        }
    }

    /// v2: a row can always be started again. A node whose plugin instance was lost (its process
    /// ended) or did not open opens again, as Apply opens a device that failed.
    fn reopen_failed(&mut self, id: &str) -> bool {
        let Some(node) = self.nodes.iter_mut().find(|node| node.id == id && matches!(node.instance, Instance::Failed(_))) else { return false };
        node.instance = Instance::Opening;
        let type_id = node.type_id.clone();
        self.plugins.open(&node_instance(id), &type_id, &json!({}), &json!({}));
        true
    }

    pub(crate) fn run_started(&mut self, id: &str) {
        if let Some(run) = self.run_mut(id).filter(|run| run.state == "starting") { run.state = "running".into(); }
    }

    /// The start made the run's directory and wrote its start.json there.
    pub(crate) fn run_directory(&mut self, id: &str, directory: PathBuf) {
        let Some(run) = self.run_mut(id) else { return };
        if let Some(record) = &mut run.start_record { record["run_id"] = json!(directory.file_name().map(|name| name.to_string_lossy().into_owned())); }
        run.directory = Some(directory);
    }

    /// A run's `run.json` was written (or why not).
    pub(crate) fn run_recorded(&mut self, id: &str, record: Value, written: Result<Value, String>) {
        match written {
            Ok(_) => if let Some(run) = self.run_mut(id) { run.record = Some(record); },
            Err(failure) => self.notes.push(format!("{id}: the run record could not be written: {failure}")),
        }
    }

    pub(crate) fn run_ready(&mut self, id: &str) {
        let Some(run) = self.run_mut(id) else { return };
        if run.terminal() || run.state == "stopping" { return; }
        run.ready = true;
        if run.state == "starting" { run.state = "running".into(); }
        if let Some((parent, ticket, completion)) = run.acquisition.clone().filter(|(_, _, completion)| completion == "ready") {
            run.acquisition = None;
            let row = run.row();
            let _ = completion;
            self.plugins.acquired(&parent, ticket, Ok(row));
        }
    }

    /// A parent run asks for its acquisition node (v2 `restart_logic`).
    pub(crate) fn run_acquire(&mut self, parent: &str, ticket: u64, child: &str, completion: &str, host: &mut dyn Host) {
        let refuse = |workbench: &mut Self, error: String| workbench.plugins.acquired(parent, ticket, Err(error));
        let Some(parent_node) = self.run(parent).filter(|run| !run.terminal()).map(|run| run.node.clone()) else { return refuse(self, "the asking run has ended".into()) };
        // v2 _restart_acquisition: a run asked to stop starts nothing more.
        if self.run(parent).is_some_and(|run| run.state == "stopping") { return refuse(self, "stopped before acquisition restart".into()); }
        let caller = self.run(parent).unwrap();
        let Some(descriptor) = self.node(&parent_node).and_then(|node| self.catalog.get(&node.type_id)) else { return refuse(self, "the caller is unavailable".into()) };
        let spec = descriptor.node();
        let selected = spec.acquisition_input.as_ref().filter(|name| descriptor.parameters.iter().any(|field| &field.name == *name && fields::enabled(field, &caller.frozen.values)))
            .and_then(|field| caller.frozen.values.get(field)).and_then(Value::as_str);
        if !matches!(completion, "ready" | "terminal") || completion != spec.acquisition_completion.as_deref().unwrap_or("ready") || selected != Some(child) {
            return refuse(self, "acquisition must match this run's declared selection and completion".into());
        }
        let available = self.node(child).and_then(|node| self.catalog.get(&node.type_id)).is_some_and(|descriptor|
            descriptor.node().node_kind == "measurement" && (completion == "terminal" || descriptor.node().reports_ready));
        if !available { return refuse(self, "the selected acquisition is not an available Measurement".into()); }
        let source = &caller.frozen.draft.source_signal;
        if completion == "terminal" && !source.is_empty() && !self.chain(self.producer(source, host), host).any(|node| node.id == child) {
            return refuse(self, "the source does not derive from the selected acquisition".into());
        }
        let Some(node) = self.node(child) else { return refuse(self, format!("No logic node {child:?}")) };
        if node.id == parent_node { return refuse(self, "A run cannot acquire itself".into()); }
        let request = Some((parent.to_owned(), ticket, completion.to_owned()));
        if let Err(error) = self.start_node(child, None, parent, request.clone(), host) { self.not_started(child, request, &error); }
    }

    pub(crate) fn run_finished(&mut self, id: &str, outcome: &str, error: Option<Value>, generation: Option<String>, host: &mut dyn Host) {
        let Some(run) = self.run_mut(id) else { return };
        if run.terminal() { return; }
        run.state = match outcome { "completed" | "stopped" | "failed" => outcome.to_owned(), _ => "failed".to_owned() };
        run.ended_at = Some(workspace::utc_now());
        run.request = None;
        if generation.is_some() { run.generation = generation; }
        // A failure its source run's end explains names the upstream node that ended it, and why.
        let failed = run.state == "failed";
        let lost = run.source_lost.clone();
        let cause = lost.as_ref().filter(|_| failed).map(|lost| lost.cause.clone());
        let error = match (error, &cause) {
            (Some(Value::Object(mut error)), Some(cause)) => { error.insert("cause".into(), json!(cause)); Some(Value::Object(error)) }
            (error, _) => error,
        };
        let said = error.as_ref().map(|error| error["message"].as_str().map_or_else(|| error.to_string(), str::to_owned)).or_else(|| failed.then(|| "the run failed".to_owned()))
            .map(|message| match cause { Some(cause) => format!("{message} ({cause})"), None => message });
        run.error = said.clone();
        let (node_id, acquisition, preview_panels) = (run.node.clone(), run.acquisition.take(), std::mem::take(&mut run.preview_panels));
        let record = run.start_record.as_ref().map(|start| json!({"schema": "zlc.task-run", "run_id": start["run_id"], "task": start["task"],
            "input": start["input"], "status": {"state": run.state, "started_at": run.started_at, "ended_at": run.ended_at,
            "progress": run.progress, "stop_reason": run.stop_reason}, "artifacts": run.artifacts, "error": error}));
        let directory = run.directory.clone();
        let row = run.row();
        if let (Some(record), Some(directory)) = (record, directory) {
            let ticket = self.ticket(Ticket::RunRecord { run: id.to_owned(), record: record.clone() });
            let path = directory.join("run.json");
            self.plugins.work(ticket, crate::Lane::Files, Box::new(move || workspace::write_readable(&path, &record).map(|_| Value::Null)));
        }
        if let Some((parent, ticket, completion)) = acquisition {
            let reply = if outcome == "completed" && completion == "terminal" { Ok(row) } else {
                let why = said.as_ref().map_or_else(String::new, |said| format!(": {said}"));
                Err(format!("the acquisition ended {outcome} before the requested {completion}{why}"))
            };
            self.plugins.acquired(&parent, ticket, reply);
        }
        self.stop_acquisitions(id, "its parent run ended", host);
        self.cancel_bench(id);
        for panel in preview_panels { host.close_panel(&panel); self.board.remove(&panel); }
        // Its consumers lose their source run with it: for the upstream end that ended it, else for its own failure.
        let name = self.node(&node_id).map_or_else(|| node_id.clone(), |node| node.name.clone());
        let own = said.as_ref().filter(|_| failed).map(|said| SourceLost { cause: format!("{name} failed: {said}"), by: None });
        if let Some(passed) = lost.or(own) { self.sources_lost(&node_id, &passed, host); }
        // How it ended, in its line's place (a removed node's "removed" then follows).
        // A stopped run says how it ended only when it did not end as asked: the plugin host had to
        // stop it (zlc_plugin.host._Stopper), or something went wrong as it left.
        let ended = match &said {
            Some(said) if failed => (format!("{name} failed: {said}"), "error"),
            Some(said) if outcome == "stopped" => (format!("{name} stopped: {said}"), "warning"),
            _ => (format!("{name} {outcome}"), "task"),
        };
        self.follow_run_line(id, ended, false);
        if let Ok(node) = self.node_mut(&node_id) {
            if let Some(said) = said.filter(|_| failed) {
                node.error = Some(if node.follow.is_some() { format!("failed; restarts with the source's next run: {said}") } else { said });
            }
            if node.removing { self.retire_node(&node_id); }
        }
        self.close_released();
    }

    /// Declared previews get a panel once their signal first publishes in this run.
    pub(crate) fn open_previews(&mut self, host: &mut dyn Host) {
        let signals = host.signals();
        let mut wanted = Vec::new();
        for node in self.nodes.iter().filter(|node| node.auto_preview) {
            let Some(run) = node.run.as_deref().and_then(|id| self.run(id)) else { continue };
            let Some(descriptor) = self.catalog.get(&node.type_id) else { continue };
            for preview in &run.frozen.previews {
                let signal = self.preview_signal(node, preview);
                if run.previewed.contains(&signal) { continue; }
                let Some(published) = self.source_published(&signals, &signal) else { continue };
                if run.preview_baseline.get(&signal).cloned().flatten().as_deref() == Some(published.generation.as_str()) { continue; }
                let task = descriptor.node().node_kind == "task";
                wanted.push((node.id.clone(), run.id.clone(), signal, preview.plot_kind.clone(), preview.semantic.clone(), task));
            }
        }
        for (node, run, signal, kind, semantic, task) in wanted {
            if let Some(record) = self.run_mut(&run) { record.previewed.insert(signal.clone()); }
            let kind = if kind.is_empty() { "image" } else { &kind };
            let key = format!("{signal}|{kind}");
            let panels = host.panels();
            // The panel this preview opened before is it still, however the operator has
            // changed it since (another channel, another kind).
            let opened = self.node(&node).and_then(|node| node.preview_panels.get(&key));
            if opened.is_some_and(|opened| panels.iter().any(|panel| panel.panel == *opened)) { continue; }
            // Else a panel showing the declared view: a run can request a different view of
            // the same signal, so match only the declared choices, and let a panel keep its
            // other authored settings.
            let shown = panels.iter().find(|panel| panel.signal == signal && panel.kind == kind
                && semantic.as_object().is_none_or(|fields| fields.iter().all(|(key, value)| panel.target["semantic"].get(key) == Some(value))));
            if let Some(shown) = shown.map(|panel| panel.panel.clone()) {
                if let Ok(node) = self.node_mut(&node) { node.preview_panels.insert(key, shown); }
                continue;
            }
            let target = if semantic.is_object() { json!({"semantic": semantic}) } else { json!({}) };
            match host.add_panel("", &signal, kind, 1, target) {
                Ok(panel) => {
                    self.board.add(&panel);
                    if let Ok(node) = self.node_mut(&node) { node.preview_panels.insert(key, panel.clone()); }
                    if task { if let Some(record) = self.run_mut(&run) { record.preview_panels.push(panel); } }
                }
                Err(error) => self.notes.push(format!("preview {signal}: {error}")),
            }
        }
    }

    /// Source choices for a node: published signals and other nodes' outputs.
    fn source_choices(&self, node: &Node, signals: &[SignalInfo]) -> Vec<String> {
        let own: BTreeSet<String> = self.node_outputs(node).into_iter().map(|(signal, _)| signal).collect();
        let wanted = self.catalog.get(&node.type_id).and_then(|item| item.node().inputs.first().cloned());
        let Some(input) = wanted else { return Vec::new() };
        let mut names: Vec<(String, Option<String>)> = self.nodes.iter().filter(|other| other.id != node.id).flat_map(|other| self.node_outputs(other)).collect();
        for signal in signals { if !names.iter().any(|(name, _)| name == &signal.name) { names.push((signal.name.clone(), None)); } }
        names.into_iter().filter(|(name, contract)| !own.contains(name)
                && input.contract.as_ref().is_none_or(|wanted| contract.as_ref().is_none_or(|contract| contract == wanted)))
            .map(|(name, _)| name).collect()
    }

    /// v2 _source_choices of a whole-bundle input: one entry per producer (once published, per
    /// owner: a panel's ROI and fit are two), keyed by the member the draft names, else its
    /// first, read as its members in the bundle's order: `Occupancy 1/counts, occupied, frame_judged`.
    fn bundle_choices(&self, node: &Node, sources: &[String], signals: &[SignalInfo]) -> Vec<(String, String)> {
        let mut bundles: Vec<((bool, String), Vec<&String>)> = Vec::new();
        for key in sources {
            let owner = match signals.iter().find(|info| &info.name == key) {
                Some(info) => (true, info.owner.clone()),
                None => (false, split_signal(key).map_or_else(|| key.clone(), |(producer, _)| producer.to_owned())),
            };
            match bundles.iter_mut().find(|(known, _)| *known == owner) { Some((_, members)) => members.push(key), None => bundles.push((owner, vec![key])) }
        }
        let output = |key: &str| split_signal(key).map_or_else(|| key.rsplit('/').next().unwrap_or(key).to_owned(), |(_, output)| output.to_owned());
        bundles.into_iter().map(|(_, mut members)| {
            let anchor = members.iter().find(|key| ***key == node.draft.source_signal).copied().unwrap_or(members[0]);
            // v2 _bundle_order: its publication's members, else its producer node's declared outputs.
            let generation = signals.iter().find(|info| &info.name == anchor).map(|info| info.generation.as_str());
            let order: Vec<String> = match generation {
                Some(generation) => signals.iter().filter(|info| info.generation == generation).map(|info| info.name.clone()).collect(),
                None => split_signal(anchor).and_then(|(producer, _)| self.node(producer)).map(|producer| self.node_outputs(producer).into_iter().map(|(signal, _)| signal).collect()).unwrap_or_default(),
            };
            members.sort_by_key(|key| order.iter().position(|known| known == *key).unwrap_or(order.len()));
            let text = std::iter::once(self.signal_label(members[0])).chain(members[1..].iter().map(|key| output(key))).collect::<Vec<_>>().join(", ");
            (anchor.clone(), text)
        }).collect()
    }

    /// A signal spelled with node names: `Camera measurement/frames`.
    pub fn signal_label(&self, signal: &str) -> String {
        match split_signal(signal) {
            Some((producer, output)) => format!("{}/{output}", self.producer_text(producer)),
            None => signal.to_owned(),
        }
    }

    pub(crate) fn node_row(&self, node: &Node, signals: &[SignalInfo], host: &dyn Host) -> Value {
        let descriptor = self.catalog.get(&node.type_id);
        // A draft its plugin is still starting for, checking, or reading the files of, shows what the
        // newest answers it has say (its type's for a new node); a Start waits for its own (v2 answered at once).
        let known = descriptor.is_some_and(|item| item.node().queries.iter()
            .filter(|name| DRAFT_QUERIES.contains(&name.as_str()) && ![ADMIT_SOURCE, ADMIT].contains(&name.as_str())).all(|name| node.answers.contains_key(name)));
        let Admission { checking, opening, issues } = self.admission(node, None, host);
        let run = node.run.as_deref().and_then(|id| self.run(id));
        let active = run.filter(|run| !run.terminal());
        let running = self.configured(node).map_or(&node.draft, |frozen| &frozen.draft);
        let edited = *running != node.draft;
        let source = &running.source_signal;
        let editor_facts = node.answers.get(EDITOR_FACTS).map(|(_, answer)| answer);
        let sources = self.source_choices(node, signals);
        let bundle = descriptor.and_then(|item| item.node().inputs.first()).is_some_and(|input| input.select_bundle);
        let (phase, mut state, mut status) = if node.removing {
            ("removing", "running", "removing: stopping first".to_owned())
        } else if let Some(run) = active {
            let text = match (&run.request, &run.progress, run.state.as_str()) {
                (Some(request), _, _) => format!("waiting for the operator: {}", request["title"].as_str().unwrap_or("input")),
                (_, Some(progress), _) => progress_text(progress),
                (_, _, "starting") => "starting".to_owned(),
                (_, _, "stopping") => "stopping".to_owned(),
                _ => if run.ready || descriptor.is_some_and(|item| !item.node().reports_ready) { "running".to_owned() } else { "preparing".to_owned() },
            };
            // A Restart under way shows as a waiting Start does, beside what the run does; the run
            // stops once its successor is prepared.
            let restart = if run.state == "stopping" { None } else if node.start_after_check.is_some() { Some("restarting once the draft is checked") }
                else if node.preparing.is_some() { Some("building the candidate run") } else { None };
            match restart {
                Some(restart) => ("waiting", "running", format!("{text}; {restart}")),
                None => (if run.state == "stopping" { "stopping" } else if run.state == "starting" { "starting" } else { "running" }, "running", text),
            }
        } else if node.preparing.is_some() {
            ("waiting", "running", "building the candidate run".to_owned())
        } else if node.start_after_check.is_some() {
            ("waiting", "running", "starting once the draft is checked".to_owned())
        } else if let Some(pending) = &node.pending {
            let holders: BTreeSet<String> = self.conflicting_nodes(&self.frozen_claims(&node.type_id, &pending.frozen))
                .into_iter().filter(|holder| *holder != node.id).filter_map(|holder| self.node(&holder).map(|other| other.name.clone()))
                .chain(self.awaited(&node.id, host).into_iter().map(|other| other.name.clone())).collect();
            let holders = if holders.is_empty() { self.unsettled(node, host).map(|source| self.signal_label(source)).into_iter().collect() } else { holders };
            ("waiting", "running", if holders.is_empty() { "restart queued".to_owned() } else { format!("waiting for {}", holders.into_iter().collect::<Vec<_>>().join(", ")) })
        } else if node.follow.is_some() {
            let sealed = signals.iter().any(|signal| signal.name == *source && signal.sealed);
            ("following", if node.error.is_some() { "warning" } else { "running" },
             node.error.clone().unwrap_or_else(|| format!("following {} ({})", self.signal_label(source), if sealed { "source stopped" } else { "waiting for the signal" })))
        } else if let Some(error) = &node.error {
            ("idle", "error", error.clone())
        } else if let Some(first) = issues.iter().chain(&opening).chain(checking.iter().filter(|_| !known)).next() {
            ("idle", "draft", format!("Draft: {first}"))
        } else {
            ("idle", "idle", run.map(|run| run.state.clone()).unwrap_or_else(|| "not started".to_owned()))
        };
        if edited { status.push_str(" · edited"); }
        if active.is_some() {
            if let Some(error) = &node.error {
                state = "warning";
                status.push_str(&format!("; Restart refused: {error}"));
            }
        }
        let device_choices: Map<String, Value> = descriptor.map(|item| Self::active_requirements(item, &node.draft.values).into_iter()
            .map(|requirement| {
                let mut choices: Vec<Value> = self.device_options(&requirement.capability).into_iter().map(|(id, role)| json!([id, role])).collect();
                if let Some(held) = node.draft.device_keys.get(&requirement.argument).filter(|key| !key.is_empty()) {
                    if !choices.iter().any(|choice| choice[0] == held.as_str()) {
                        choices.push(json!([held, format!("{} (unavailable)", self.device_role(held))]));
                    }
                }
                (requirement.argument.clone(), Value::Array(choices))
            }).collect()).unwrap_or_default();
        let problems: Vec<(String, String)> = descriptor.map(|item| item.parameters.iter().filter_map(|field| {
            let value = node.draft.values.get(&field.name).cloned().unwrap_or(Value::Null);
            fields::project(field, &value, true).err().map(|error| (field.name.clone(), error))
        }).collect()).unwrap_or_default();
        let controls: Vec<Value> = descriptor.map(|item| {
            let mut controls = fields::controls(&item.parameters, &self.draft_values(node), "field", &problems);
            // Shown, not the operator's (v2 project_logic_schema): a derived field, with its
            // description as the reason, and one the chosen device cannot do, with the device's.
            let unavailable = node.answers.get("resolve_field_availability").and_then(|(_, answer)| answer.as_ref().ok()).and_then(Value::as_object);
            for (control, field) in controls.iter_mut().zip(&item.parameters) {
                let reason = unavailable.and_then(|reasons| reasons.get(&field.name)).and_then(Value::as_str).filter(|reason| !reason.trim().is_empty())
                    .map(str::to_owned).or_else(|| field.derived.then(|| field.description.clone().unwrap_or_default()));
                if let Some(reason) = reason { control["unavailable_reason"] = json!(reason); }
            }
            // A unit the draft decides (a trigger level is typed in its channel's).
            let units = node.answers.get("resolve_field_units").and_then(|(_, answer)| answer.as_ref().ok()).and_then(Value::as_object);
            for (name, unit) in units.into_iter().flatten() {
                if let Some(control) = controls.iter_mut().find(|control| control["name"] == name.as_str()) { control["unit"] = unit.clone(); }
            }
            // Options the draft decides (an SLM rearrangement's imaging periods are its pulse's
            // periods): the field is a choice of them; a held value not among them stays, unavailable.
            let offered = node.answers.get("resolve_field_choices").and_then(|(_, answer)| answer.as_ref().ok()).and_then(Value::as_object);
            for (name, choices) in offered.into_iter().flatten() {
                let Some(control) = controls.iter_mut().find(|control| control["name"] == name.as_str()) else { continue };
                let mut choices = choices.as_array().cloned().unwrap_or_default();
                let held = control["value"].clone();
                if !held.is_null() && held != json!("") && !choices.iter().any(|choice| choice[0] == held) {
                    choices.push(json!([held.clone(), format!("{} (unavailable)", held.as_str().map(str::to_owned).unwrap_or_else(|| held.to_string()))]));
                }
                control["kind"] = json!("choice");
                control["choices"] = Value::Array(choices);
            }
            if let Some(control) = item.node().acquisition_input.as_ref()
                .and_then(|name| controls.iter_mut().find(|control| control["name"] == name.as_str())) {
                let terminal = item.node().acquisition_completion.as_deref() == Some("terminal");
                let mut choices = vec![json!(["", "None"])];
                choices.extend(self.nodes.iter().filter(|other| other.id != node.id
                    && self.catalog.get(&other.type_id).is_some_and(|descriptor| descriptor.node().node_kind == "measurement"
                        && (terminal || descriptor.node().reports_ready)))
                    .map(|other| json!([other.id, other.name])));
                let held = control["value"].as_str().unwrap_or("");
                if !held.is_empty() && !choices.iter().any(|choice| choice[0] == held) {
                    let label = self.node(held).map(|node| node.name.as_str()).unwrap_or(held);
                    choices.push(json!([held, format!("{label} (unavailable)")]));
                }
                control["kind"] = json!("choice");
                control["allow_none"] = json!(false); // None is the declared empty string, not a second null option.
                control["choices"] = Value::Array(choices);
            }
            // A path field (v2 FluentPathEdit) names a file of its resource's collection folder, offered
            // as "<label> (*.json)" with Refresh (v2 _project_resource_field), or a folder under the
            // workspace (_project_folder_field); a relative text names a path in `directory`.
            for control in controls.iter_mut().filter(|control| control["kind"] == "path") {
                let label = control["label"].as_str().unwrap_or_default().to_owned();
                match item.node().workspace_resources.iter().find(|spec| control["name"] == spec.field.as_str()) {
                    Some(spec) => {
                        let directory = self.workspace.root.join(&spec.directory);
                        let patterns: Vec<String> = spec.suffixes.iter().map(|suffix| format!("*{suffix}")).collect();
                        control["filter"] = json!(format!("{label} ({})", patterns.join(" ")));
                        control["description"] = json!(format!("Choose a file from {}", directory.display()));
                        control["refreshable"] = json!(true);
                        control["directory"] = json!(directory);
                    }
                    None => {
                        control["description"] = json!(format!("Choose a folder under {}", self.workspace.root.display()));
                        control["directory"] = json!(self.workspace.root);
                    }
                }
            }
            controls
        }).unwrap_or_default();
        // What the node is set to and does; what its page is drawn from is its form (lib.rs `FORM`).
        let mut row = json!({
            "node_id": node.id, "name": node.name, "type_id": node.type_id,
            "node_kind": descriptor.map(|item| item.node().node_kind.clone()).unwrap_or_default(),
            "label": descriptor.map(TypeDescriptor::label).unwrap_or(&node.type_id),
            "draft_revision": node.revision,
            "values": node.draft.values,
            "source_signal": node.draft.source_signal,
            "device_keys": node.draft.device_keys,
            "artifact_inputs": node.draft.artifact_inputs,
            "auto_preview": node.auto_preview,
            "outputs": self.node_outputs(node).into_iter().map(|(signal, contract)| json!({"signal": signal, "contract": contract,
                "label": self.signal_label(&signal), "shape": signals.iter().find(|item| item.name == signal).map(|item| item.shape.clone())})).collect::<Vec<_>>(),
            "issues": issues, "can_start": issues.is_empty(), "edited": edited,
            "can_stop": phase != "idle",
            "state": state, "status": status, "phase": phase,
        });
        let mut form = json!({
            "description": descriptor.map(|item| item.description.clone()).unwrap_or_default(),
            // The source row's words; none where the draft uses no dataset input (v2 source_required).
            "source_label": descriptor.and_then(|item| source_input(item.node(), &fields::effective(&item.parameters, &node.draft.values))).map(source_words),
            // The field that turns the source row on, if one does: the row stands under that field, as a gated device does.
            "source_gate": descriptor.and_then(|item| source_input(item.node(), &fields::effective(&item.parameters, &node.draft.values)))
                .and_then(|input| input.enabled_when.as_ref().map(|(field, _)| field.clone())),
            "source_choices": if bundle { self.bundle_choices(node, &sources, signals).into_iter().map(|(key, text)| json!([key, text])).collect::<Vec<_>>() }
                else { sources.iter().map(|name| json!([name, self.signal_label(name)])).collect::<Vec<_>>() },
            // Its Signal picker (v2 _source_choices): the sources under their producers; a bundle is offered flat, one entry per producer.
            "source_tree": (!bundle).then(|| self.source_tree(&sources, &node.draft.source_signal)),
            "device_choices": device_choices,
            "editor_facts_error": editor_facts.and_then(|answer| answer.as_ref().err()),
            // `editor_facts` is not the answer for this draft and check (none yet; its type's for a new
            // node, its plugin still opening; an older draft's, its plugin failed), or is asked again.
            "editor_facts_pending": self.has_editor(node) && !node.checked(EDITOR_FACTS, node.check),
            "artifact_specs": descriptor.map(|item| item.node().artifact_inputs.iter().map(|spec| json!({"name": spec.name, "label": spec.label,
                "file_filter": spec.file_filter, "required": spec.required.unwrap_or(true), "frame_claims": spec.frame_claims})).collect::<Vec<_>>()).unwrap_or_default(),
            "device_labels": descriptor.map(|item| item.node().devices.iter().map(|requirement| (requirement.argument.clone(), json!(words(&requirement.argument))))
                .collect::<Map<String, Value>>()).unwrap_or_default(),
            // A device a field turns on stands under that field, with the rows the field gates.
            "device_gates": descriptor.map(|item| item.node().devices.iter()
                .filter_map(|requirement| requirement.enabled_when.as_ref().map(|(field, _)| (requirement.argument.clone(), json!(field))))
                .collect::<Map<String, Value>>()).unwrap_or_default(),
            "preview_offered": !self.node_previews(node).is_empty(),
            // v2 _producer_projection: the draft fields a selector of its output writes.
            "selector_fields": descriptor.map(|item| {
                let mut names: Vec<&str> = Vec::new();
                for name in item.node().selection_mappings.iter().flat_map(|mapping| &mapping.draft_fields) { if !names.contains(&name.as_str()) { names.push(name); } }
                names
            }).unwrap_or_default(),
        });
        // json! copies what it is given (it serializes a reference): the large parts -- the form's
        // controls, the plugin's editor model and the run -- go in by move and by clone.
        form["controls"] = Value::Array(controls);
        form["editor_facts"] = editor_facts.and_then(|answer| answer.as_ref().ok()).cloned().unwrap_or(Value::Null);
        row["run"] = run.map(Run::row).unwrap_or(Value::Null);
        row[crate::FORM] = form;
        row
    }

    /// Node types for the Add node chooser.
    pub(crate) fn node_types(&self) -> Vec<Value> {
        self.catalog.nodes().filter(|item| item.addable.unwrap_or(true)).map(|item| {
            let declared = item.node().queries.iter().any(|name| name == "declare_outputs");
            let publishes = if declared { "what its draft declares".to_owned() }
                else if item.node().outputs.is_empty() { "nothing".to_owned() }
                else { item.node().outputs.iter().map(|output| output.name.clone()).collect::<Vec<_>>().join(", ") };
            json!({"type_id": item.type_id, "label": item.label(), "node_kind": item.node().node_kind, "publishes": publishes,
                   "description": item.description})
        }).collect()
    }

    /// This session's runs, or one node's, the newest first: those going on and the last 50 that ended (`trim_runs`).
    pub fn list_runs(&self, node: Option<&str>) -> impl Iterator<Item = Value> {
        self.runs.iter().rev().filter(move |run| node.is_none_or(|node| run.node == node)).map(Run::row)
    }

    /// The node whose run that is.
    pub fn node_of(&self, run: &str) -> Option<&str> { self.run(run).map(|run| &*run.node) }

    /// One run whole, with the record in its folder: run.json once it has ended, until then what that begins with, start.json.
    pub fn get_run(&self, id: &str) -> Option<Value> {
        let run = self.run(id)?;
        let mut row = run.row();
        row["record"] = run.record.as_ref().or(run.start_record.as_ref()).cloned().unwrap_or(Value::Null);
        Some(row)
    }

    /// Every type in its short row, or the one named whole. All of them whole is more than a client's model is ever
    /// shown of one reply.
    pub(crate) fn list_plugins(&self, type_id: Option<&str>) -> Result<Value, String> {
        let types: Vec<Value> = match type_id {
            None => self.catalog.types.iter().map(crate::TypeDescriptor::summary).collect(),
            Some(named) => {
                let item = self.catalog.get(named).ok_or_else(|| format!("No plugin type {named:?} (list_plugins names them)"))?;
                let mut row = item.summary();
                row["parameters"] = Value::Array(fields::controls(&item.parameters, &fields::defaults(&item.parameters), "field", &[]));
                if let Some(node) = &item.node {
                    row["node"] = json!({"node_kind": node.node_kind, "outputs": node.outputs.iter().map(|output| json!({"name": output.name, "contract": output.contract})).collect::<Vec<_>>(),
                        "inputs": node.inputs.iter().map(|input| json!({"name": input.name, "label": input.label, "contract": input.contract, "delivery": input.delivery})).collect::<Vec<_>>(),
                        "devices": node.devices.iter().map(|requirement| json!({"capability": requirement.capability, "argument": requirement.argument})).collect::<Vec<_>>(),
                        "artifact_inputs": node.artifact_inputs.iter().map(|spec| json!({"name": spec.name, "label": spec.label, "frame_claims": spec.frame_claims})).collect::<Vec<_>>(),
                        "reports_ready": node.reports_ready, "acquisition_input": node.acquisition_input});
                }
                row["commands"] = crate::apparatus::command_rows(&item.commands);
                vec![row]
            }
        };
        Ok(json!({"types": types, "errors": self.catalog.errors.iter().map(|(module, reason)| json!({"module": module, "reason": reason})).collect::<Vec<_>>()}))
    }
}

/// The dataset input a draft uses: the first whose enabled_when its values meet (v2 dataset_inputs).
fn source_input<'a>(spec: &'a crate::types::NodeSpec, effective: &Map<String, Value>) -> Option<&'a crate::types::InputSpec> {
    spec.inputs.iter().find(|input| input.enabled_when.as_ref()
        .is_none_or(|(controller, offered)| offered.iter().any(|value| effective.get(controller).unwrap_or(&Value::Null) == value)))
}

/// What the source row and its draft issues call that input (v2 source_label): a bundle input is
/// chosen as a producer's whole bundle; any other reads its name as words ("Frames", "Occupied").
fn source_words(input: &crate::types::InputSpec) -> String {
    if input.select_bundle { "Signal bundle".to_owned() } else { words(&input.name) }
}

/// An identifier as words, first letter capital (`camera_adapter` → `Camera adapter`).
/// v2 `name_words`: a snake_case name read out as words, sentence case, with the
/// lab's acronyms in capitals ("SLM feedback", "RF", "Fit params").
pub(crate) fn words(name: &str) -> String {
    const ACRONYMS: [&str; 9] = ["api", "dac", "daq", "id", "psf", "rf", "roi", "slm", "ttl"];
    let words: Vec<String> = name.replace(['_', '.'], " ").split_whitespace().enumerate().map(|(index, word)| {
        if ACRONYMS.contains(&word.to_lowercase().as_str()) { return word.to_uppercase(); }
        let mut chars = word.chars();
        match (index, chars.next()) { (0, Some(first)) => first.to_uppercase().chain(chars).collect(), _ => word.to_owned() }
    }).collect();
    words.join(" ")
}

fn progress_text(progress: &Value) -> String {
    let message = progress["message"].as_str().unwrap_or("");
    match (progress["current"].as_u64(), progress["total"].as_u64()) {
        (Some(current), Some(total)) => {
            let width = total.to_string().len();
            format!("{message} {current:0width$}/{total}").trim().to_owned()
        }
        (Some(current), None) => format!("{message} {current}").trim().to_owned(),
        _ => if message.is_empty() { "running".to_owned() } else { message.to_owned() },
    }
}
