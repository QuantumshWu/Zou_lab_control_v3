//! The apparatus: the Device Manager draft (`zlc.installation`) and the live
//! device instances it was applied to. A draft edit touches no device;
//! `apply_devices` opens what the draft adds or changes and closes what it
//! removes, after the runs that hold those devices have stopped.
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value, json};
use zlc_core::units::{DEFAULT_UNITS, NO_PREFIX, Number, format_quantity, format_reading};

use crate::logic::in_use;
use crate::{Host, Ticket, Workbench, fields, text, workspace};

pub const FORMAT: &str = "zlc.installation";
const ENTRY_KEYS: [&str; 4] = ["instance_id", "role", "type_id", "parameters"];
/// A device entry's optional key: the unit the operator reads each field in (field -> spelling).
const UNITS: &str = "units";
/// How long an Apply or Close waits for the runs it stopped (v2 device maintenance), and a client's reply for what its
/// command set going.
pub(crate) const MAINTENANCE_WAIT: std::time::Duration = std::time::Duration::from_secs(30);

/// One device of the apparatus. `units`: the spelling the operator picked in Device Control for each
/// field they read in another (field -> unit), kept with the apparatus; a field not named is read,
/// recorded and offered to a scan in the device's own unit.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry { pub instance_id: String, pub role: String, pub type_id: String, pub parameters: Map<String, Value>, pub units: BTreeMap<String, String> }

impl Entry {
    fn tree(&self) -> Value {
        let mut tree = json!({"instance_id": self.instance_id, "role": self.role, "type_id": self.type_id, "parameters": self.parameters});
        if !self.units.is_empty() { tree[UNITS] = json!(self.units); }
        tree
    }
}

/// One find of the last hardware scan: the row it would add, and the scan's one line on what hardware it found
/// (`note`, for the operator: an addressing card's bus and location). The line is the scan's, never the row's:
/// Add puts the entry alone into the draft, so it is in no apparatus file.
#[derive(Clone, Debug, PartialEq)]
pub struct Find { pub entry: Entry, pub note: Option<String> }

impl Find {
    fn tree(&self) -> Value {
        let mut tree = self.entry.tree();
        if let Some(note) = &self.note { tree["note"] = json!(note); }
        tree
    }
}

pub struct Apparatus {
    pub path: PathBuf,
    pub simulation: Map<String, Value>,
    pub draft: Vec<Entry>,
    /// The draft as last read or saved (dirty = differs).
    baseline: Value,
    pub discovered: Vec<Find>,
    /// Why the file at `path` was not read in full (it could not be read, or entries or
    /// settings were left out): the draft is not that file, and Save does not replace it
    /// unless asked to (v2 `_path_unread`).
    pub unread: Option<String>,
}

impl Apparatus {
    pub fn empty(path: PathBuf) -> Self {
        let mut apparatus = Self { path, simulation: Map::new(), draft: Vec::new(), baseline: Value::Null, discovered: Vec::new(), unread: None };
        apparatus.baseline = apparatus.tree();
        apparatus
    }
    pub fn tree(&self) -> Value {
        json!({"format": FORMAT, "simulation": self.simulation, "devices": self.draft.iter().map(Entry::tree).collect::<Vec<_>>()})
    }
    /// Changed since read or saved.
    pub fn edited(&self) -> bool { self.tree() != self.baseline }
    /// Not what its file holds: changed, or that file was not read in full.
    pub fn dirty(&self) -> bool { self.unread.is_some() || self.edited() }
    fn entry(&self, id: &str) -> Result<&Entry, String> {
        self.draft.iter().find(|entry| entry.instance_id == id).ok_or_else(|| format!("No device {id:?} in the apparatus"))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveState { Opening, Open, Closing, Failed }

/// What a reading of a device's fields asks of its instrument.
#[derive(Clone, Copy)]
pub(crate) enum Reread {
    /// All of them again, however long that takes: the operator's Refresh.
    Whole,
    /// The same where that is quick, for a reading nobody asked for: those of a slow instrument stand as
    /// they were last read or set.
    Unasked,
    /// Nothing: what its own tune just read back, or another unit of a reading at hand.
    No,
}

/// A device change in progress: v2's busy word while it runs, its line once it settles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Settling { Init, Apply, Close(String), Shutdown, Restart { device: String, port: String },
                   /// Rows opening again after their plugin process was ended to release another device.
                   Reopen(Vec<String>) }

/// A hardware scan in flight: who asked, the types still to answer (`queued`: of them, those not
/// asked yet, waiting for a type of their resource kind), what came back, the bound resources every
/// type is handed, and those of a kind a scanned type binds, which it passed over (`COM3 (n100)`).
pub struct Scan { request: u64, asked: Vec<String>, pending: Vec<String>, queued: Vec<String>, found: Vec<Find>, reasons: Vec<(String, Vec<String>)>,
                  excluded: Vec<String>, passed: Vec<String> }

/// What a row's resolve answer comes to (`pin`): the row it opens as (with what was found), the
/// values it opens with over that row for this open only, whether anything was found, and its line.
struct Pinned { row: Entry, this_open: Map<String, Value>, found: bool, line: Option<String> }

/// One live instance: what it was opened with and what it reports.
pub struct Live {
    /// The row it opened as (an open after a resolve that found nothing may have used other values
    /// for that open only: `resources` and `identity` are what it opened with).
    pub entry: Entry,
    pub state: LiveState,
    pub error: Option<String>,
    /// Its instrument stopped answering (`Event::Disconnected`; `error` says why): open here, and asked
    /// nothing until the operator's Reconnect, which is under way while `reconnecting`.
    pub lost: bool,
    pub reconnecting: bool,
    pub working_point: Value,
    pub fields: Option<Value>,
    pub fields_ticket: Option<u64>,
    /// Close once no run holds it; then open this entry, if any.
    pub close_pending: bool,
    pub close_failed: bool,
    pub reopen: Option<Entry>,
    /// The run whose claim the operator accepted tuning risk for.
    pub risk: Option<String>,
    /// Device Control: the spelling each field is read in (field -> unit) this session: the
    /// entry's kept units, then any default a window chose.
    pub units: BTreeMap<String, String>,
    /// The type it opened as, when that is not its row's (a device another
    /// computer publishes: its working point names the publisher's type).
    pub descriptor: Option<crate::TypeDescriptor>,
    /// Handed to another bench computer (Remote on): nothing here uses it meanwhile.
    pub published: bool,
    /// The physical instrument it binds (its type's identity), while it is loaded.
    pub identity: Option<String>,
    /// The physical resources it binds (its type's `resources`), while it is loaded.
    pub resources: Vec<String>,
    /// Waiting for its resolve (opening, nothing opened yet): what it leaves blank is found first.
    pub resolving: bool,
    /// This open is what a resolve found: it is not looked for again if it fails.
    pub resolved: bool,
    /// The open failure that sent it to be found again (the serial port it named could not be used
    /// at all), said with what the resolve then found.
    pub stale: Option<String>,
    /// When its open or close now under way was asked: how long it took is said when it settles.
    pub asked: Option<std::time::Instant>,
    /// The serial ports this open (and the resolve before it) met that would not open.
    pub serial_faults: Vec<crate::SerialFault>,
}

/// A device's lifecycle fact, said by the apparatus that owns it (`zlc_core::journal::lifecycle`):
/// which device -- instance, role, type -- and the event's own facts.
pub(crate) fn say_device(event: &str, entry: &Entry, facts: Value) {
    let mut line = json!({"instance": entry.instance_id, "role": entry.role, "type_id": entry.type_id});
    if let (Some(line), Value::Object(facts)) = (line.as_object_mut(), facts) { line.extend(facts); }
    zlc_core::journal::lifecycle("workbench", event, line);
}

/// The error type an open fails with when the serial port its row names cannot be used at all (not
/// present, or its driver refused): `zlc_pulse::serial::PortFault::error_type`, and
/// `zlc_atom.devices.SerialPortUnusable` for plugins. The port was a record of an earlier find.
pub(crate) const STALE_PORT: &str = "SerialPortUnusable: ";

/// A failed serial open's failure without the ports listed after it (the shared wording's ` -- `).
fn port_failure(error: &str) -> &str { error.strip_prefix(STALE_PORT).unwrap_or(error).split(" -- ").next().unwrap_or(error) }

/// Milliseconds since `asked`, if it was.
fn ms_since(asked: Option<std::time::Instant>) -> Option<f64> { asked.map(|asked| asked.elapsed().as_secs_f64() * 1e3) }

const PUBLISHED: &str = "published on the bench fabric -- withdraw Remote to control it here";

/// A live device holds what it binds while opening, open or closing, and after a close that failed.
fn holds(live: &Live) -> bool { live.close_failed || matches!(live.state, LiveState::Opening | LiveState::Open | LiveState::Closing) }

/// One device reading in words (zlc_ui `_readable_value`), as shown and exactly:
/// a number in the spelling the operator picked for its row as it stands, else
/// in the readable prefix of its own unit -- shown by the ≈ rule with the
/// field's own `step` (units::format_reading: an inexact conversion rounded,
/// "≈ -23.98 dBm"), and exactly with every digit it has (the text's tooltip);
/// anything else as itself, both ways.
/// Why Device Control does not tune a `derived` field: the device reports it.
const READ_FROM_DEVICE: &str = "Read from the device";
/// Why a field of a held device that its device does not call live-safe is not tuned.
const NOT_LIVE: &str = "Stop the active Logic; this field is not live-writable";

fn reading_text(value: &Value, unit: &str, picked: bool, step: Option<f64>) -> (String, String) {
    let number = match value {
        Value::Null => return ("\u{2014}".into(), "\u{2014}".into()),
        Value::Bool(flag) => { let text = if *flag { "True" } else { "False" }; return (text.into(), text.into()) }
        Value::String(text) => return (text.clone(), text.clone()),
        Value::Number(number) => match number.as_i64() { Some(integer) => Number::Int(integer.into()), None => Number::Float(number.as_f64().unwrap_or(f64::NAN)) },
        other => return (other.to_string(), other.to_string()),
    };
    let unit = if unit.trim().is_empty() { "1" } else { unit.trim() };
    let prefix = picked.then_some(NO_PREFIX);
    let Ok(resolved) = DEFAULT_UNITS.resolve(unit) else { return (number.text(), number.text()) };
    (format_reading(number, &resolved, prefix, step).unwrap_or_else(|_| number.text()),
     format_quantity(number, &resolved, prefix).unwrap_or_else(|_| number.text()))
}

/// The spellings a numeric field may be read in, for its unit picker (`[]`: none),
/// each under its family with its `decade` against `unit` where it is a decimal
/// shift of it (MHz of Hz: 6), else null (mW of dBm).
fn unit_choices(unit: &str) -> Vec<Value> {
    let rung = |symbol: &str| DEFAULT_UNITS.resolve(symbol).and_then(|resolved| DEFAULT_UNITS.family_and_prefix(&resolved)).ok();
    let own = rung(unit);
    DEFAULT_UNITS.choice_tree(unit).into_iter()
        .flat_map(|(trunk, leaves)| leaves.into_iter().map(move |leaf| (trunk.clone(), leaf)))
        .map(|(trunk, leaf)| {
            let decade = match (&own, rung(&leaf)) {
                (Some((family, prefix)), Some((other, shown))) if *family == other => json!(shown.exponent - prefix.exponent),
                _ => Value::Null,
            };
            json!({"value": leaf, "label": leaf, "group": trunk, "decade": decade})
        })
        .collect()
}

/// A template over a row's settings (`visa:{resource}`), each `{name}` its value as text.
fn expand(template: &str, parameters: &Map<String, Value>) -> String {
    let mut text = template.to_owned();
    for (name, value) in parameters {
        let value = match value { Value::String(text) => text.trim().to_owned(), Value::Null => String::new(), other => other.to_string() };
        text = text.replace(&format!("{{{name}}}"), &value);
    }
    text
}

/// A resource a row binds as the core names it (PLUGIN_PROTOCOL §2 `resources`): `<kind>:<value>`,
/// the kind lower-case; a serial port upper-case without its `\\.\` (`serial:COM3`), any other
/// value trimmed and lower-case, as an identity is. None: its value is blank (not bound yet).
pub(crate) fn resource(template: &str, parameters: &Map<String, Value>) -> Option<String> {
    let expanded = expand(template, parameters);
    let (kind, value) = expanded.split_once(':')?;
    let kind = kind.trim().to_lowercase();
    let value = if kind == "serial" { value.trim().trim_start_matches(r"\\.\").to_uppercase() } else { value.trim().to_lowercase() };
    (!value.is_empty() && !value.contains('{')).then(|| format!("{kind}:{value}"))
}

/// zlc_ui.status.counted: "1 device", "2 devices".
fn counted(count: usize, noun: &str) -> String { format!("{count} {noun}{}", if count == 1 { "" } else { "s" }) }

/// What a strict read of an apparatus file calls it.
pub(crate) fn what(path: &Path) -> String { format!("apparatus {}", path.display()) }

pub(crate) fn file_name(path: &Path) -> String { path.file_name().map(|name| name.to_string_lossy().into_owned()).unwrap_or_default() }

/// v2 DeviceInstanceConfig `_text`: an id, name or type is non-empty text with no surrounding space.
fn entry_text<'a>(text: Option<&'a str>, key: &str) -> Result<&'a str, String> {
    match text {
        Some(text) if !text.trim().is_empty() && text == text.trim() => Ok(text),
        _ => Err(format!("device {key} must be non-empty text with no surrounding space")),
    }
}

/// v2's one rule for a device id: that text, without `/`. Nothing else is asked of it.
fn instance_id(id: Option<&str>) -> Result<&str, String> {
    let id = entry_text(id, "instance_id")?;
    if id.contains('/') { Err("device instance_id cannot contain '/'".into()) } else { Ok(id) }
}

/// A device's commands for who is to run them: what each does, what it takes (none: nothing), and whether it only reads.
pub(crate) fn command_rows(commands: &[Value]) -> Value {
    commands.iter().map(|declared| {
        let mut row = json!({"command": declared["name"], "summary": declared["summary"]});
        if declared["read_only"] == true { row["reads"] = json!(true); }
        if declared["input_schema"]["properties"].as_object().is_some_and(|taken| !taken.is_empty()) { row["arguments"] = declared["input_schema"].clone(); }
        row
    }).collect()
}

/// The device family a plugin module belongs to: the folder under `devices/` (v2
/// UnavailableDeviceTypes.family), else the module itself.
fn module_family(module: &str) -> &str {
    let mut parts = module.split('.');
    parts.by_ref().find(|part| *part == "devices").and_then(|_| parts.next()).unwrap_or(module)
}

impl Workbench {
    fn device_type(&self, type_id: &str) -> Result<&crate::TypeDescriptor, String> {
        self.catalog.get(type_id).filter(|item| item.is_device()).ok_or_else(|| self.not_installed(&format!("No device type {type_id:?} is installed"), type_id))
    }

    /// The plugin families that did not load, one entry per reason with its families in catalogue order.
    fn unavailable_families(&self) -> Vec<(String, Vec<String>)> {
        let mut reasons: Vec<(String, Vec<String>)> = Vec::new();
        for (module, reason) in &self.catalog.errors {
            let family = module_family(module).to_owned();
            match reasons.iter_mut().find(|(known, _)| known == reason) {
                Some((_, families)) => if !families.contains(&family) { families.push(family) },
                None => reasons.push((reason.clone(), vec![family])),
            }
        }
        reasons
    }

    /// `words`, and why: the reason its family did not load (`camera.virtual` is of the camera
    /// family), else the one reason every plugin that did not load gave (no plugin environment).
    fn not_installed(&self, words: &str, type_id: &str) -> String {
        let family = type_id.split('.').next().unwrap_or(type_id);
        let unavailable = self.unavailable_families();
        let mut reasons: Vec<&str> = unavailable.iter().filter(|(_, families)| families.iter().any(|known| known == family)).map(|(reason, _)| reason.as_str()).collect();
        if reasons.is_empty() && unavailable.len() == 1 { reasons.push(&unavailable[0].0); }
        if reasons.is_empty() { words.to_owned() } else { format!("{words}: {}", reasons.join("; ")) }
    }

    /// The draft's devices whose type discovery does not have, each said as an apparatus read says it.
    pub(crate) fn uninstalled_draft(&self) -> Vec<String> {
        self.apparatus.draft.iter().filter(|entry| self.catalog.get(&entry.type_id).is_none())
            .map(|entry| self.not_installed(&format!("{}: device type {} is not installed", entry.role, entry.type_id), &entry.type_id)).collect()
    }

    /// Why `id` cannot name another device: a device of the draft or a loaded one holds it.
    /// Nodes are named apart from devices (their plugin instances under `node/`, as v2 kept
    /// them apart), so a device and a node may share an id.
    pub(crate) fn device_id_in_use(&self, id: &str) -> Option<String> {
        self.apparatus.draft.iter().find(|entry| entry.instance_id == id).map(|entry| entry.role.as_str())
            .or_else(|| self.devices.get(id).map(|live| live.entry.role.as_str()))
            .map(|role| format!("{id} is already used by device {role}"))
    }

    /// v2 `_free_name`: the family, numbered from 2, that no device holds as its id or its name.
    fn free_device_id(&self, family: &str) -> String {
        (1..).map(|n: u32| if n == 1 { family.to_owned() } else { format!("{family}{n}") })
            .find(|id| self.device_id_in_use(id).is_none() && !self.apparatus.draft.iter().any(|entry| entry.role == *id)).unwrap()
    }

    fn draft_parameters(&self, type_id: &str, parameters: &Map<String, Value>) -> Result<Map<String, Value>, String> {
        let schema = self.catalog.get(type_id).map(|item| item.parameters.clone()).unwrap_or_default();
        if self.catalog.get(type_id).is_none() { return Ok(parameters.clone()); }
        fields::project_values(&schema, parameters, false).map(|(values, _)| values)
    }

    pub(crate) fn add_device(&mut self, params: &Value) -> Result<Value, String> {
        let type_id = text(params, "type_id")?.to_owned();
        let family = self.device_type(&type_id)?.family.clone();
        let id = match params.get("instance_id").filter(|id| !id.is_null()) {
            Some(id) => {
                let id = instance_id(id.as_str())?;
                if let Some(clash) = self.device_id_in_use(id) { return Err(clash); }
                id.to_owned()
            }
            None => self.free_device_id(&family),
        };
        let role = params["role"].as_str().map(str::trim).filter(|role| !role.is_empty()).unwrap_or(&id).to_owned();
        if self.apparatus.draft.iter().any(|entry| entry.role == role) { return Err(format!("Another device is already called {role:?}")); }
        let supplied = params["parameters"].as_object().cloned().unwrap_or_default();
        let parameters = self.draft_parameters(&type_id, &supplied)?;
        self.report = (format!("added {role} ({type_id})"), "task");
        self.apparatus.draft.push(Entry { instance_id: id.clone(), role, type_id, parameters, units: BTreeMap::new() });
        Ok(json!({"device": id}))
    }

    pub(crate) fn remove_device(&mut self, id: &str) -> Result<Value, String> {
        // A loaded device the draft no longer holds is out already: Apply closes it.
        if !self.devices.contains_key(id) { self.apparatus.entry(id)?; }
        self.apparatus.draft.retain(|entry| entry.instance_id != id);
        self.report = (format!("removed {id}"), "task");
        Ok(json!({"device": id}))
    }

    pub(crate) fn edit_device(&mut self, params: &Value) -> Result<Value, String> {
        let id = text(params, "device")?;
        let mut entry = self.apparatus.entry(id)?.clone();
        if let Some(role) = params["role"].as_str() {
            let role = role.trim();
            if role.is_empty() { return Err("A device needs a name".into()); }
            entry.role = role.to_owned();
        }
        if let Some(type_id) = params["type_id"].as_str().filter(|type_id| *type_id != entry.type_id) {
            self.device_type(type_id)?;
            // A new type starts from its own defaults; nothing carries over.
            entry.type_id = type_id.to_owned();
            entry.parameters = self.draft_parameters(type_id, &Map::new())?;
        }
        if let Some(patch) = params["parameters"].as_object() {
            let mut merged = entry.parameters.clone();
            merged.extend(patch.clone());
            entry.parameters = self.draft_parameters(&entry.type_id, &merged)?;
        }
        let index = self.apparatus.draft.iter().position(|item| item.instance_id == id).unwrap();
        self.apparatus.draft[index] = entry;
        Ok(json!({"device": id}))
    }

    pub(crate) fn edit_simulation(&mut self, values: &Value) -> Result<Value, String> {
        let patch = values.as_object().ok_or("values must be an object")?;
        let mut merged = self.apparatus.simulation.clone();
        merged.extend(patch.clone());
        let fields = self.catalog.configuration_schemas.get("simulation")
            .ok_or("no installed plugin declares the simulation configuration")?;
        let (projected, _) = fields::project_values(fields, &merged, false)?;
        self.apparatus.simulation = projected;
        Ok(json!({"simulation": self.apparatus.simulation}))
    }

    /// v2 templates: every addable virtual type, or every addable hardware type, once.
    pub(crate) fn use_template(&mut self, template: &str) -> Result<Value, String> {
        // The plugin packages name their templates (v2 zlc_atom.install.templates); one that
        // needs a type this machine lacks is refused whole, as v2 did.
        let rows = self.catalog.templates.iter().find(|(name, _)| name == template).map(|(_, rows)| rows.clone())
            .ok_or_else(|| format!("Unknown template {template:?}; the installed ones are {}",
                self.catalog.templates.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", ")))?;
        let missing: Vec<&str> = rows.iter().filter(|(_, type_id)| self.catalog.get(type_id).is_none_or(|item| !item.is_device())).map(|(_, type_id)| type_id.as_str()).collect();
        if !missing.is_empty() { return Err(format!("The {template} template needs device types this machine does not offer: {}", missing.join(", "))); }
        self.apparatus.draft.clear();
        for (instance_id, type_id) in &rows { self.add_device(&json!({"type_id": type_id, "instance_id": instance_id}))?; }
        self.report = (format!("new {template} apparatus draft"), "task");
        Ok(json!({"devices": self.apparatus.draft.iter().map(|entry| &entry.instance_id).collect::<Vec<_>>()}))
    }

    /// Scan hardware (v2 DeviceManagerPresenter.discover): every type with a scan is asked in
    /// its plugin process, at once but for one rule -- types whose declared resources share a kind
    /// (`serial` of `serial:{port}`, `visa`) are asked one after another, in the catalogue's
    /// order, each once the one before it answered (or missed its deadline): each opens every free
    /// resource of its kind at once, and two such scans would find each other's ports in use.
    /// Types of other kinds, and types that bind nothing, scan beside them. Nothing found is
    /// opened or joins the draft. The reply comes when every type has answered (or missed its deadline).
    pub(crate) fn discover_devices(&mut self, request: u64) -> Result<Option<Value>, String> {
        self.not_scanning()?;
        // v2 discover: a device change under way (opening what is on the bus) is not scanned over.
        if self.settling.is_some() || self.devices.values().any(|live| matches!(live.state, LiveState::Opening | LiveState::Closing)) {
            return Err("finish the current device change before scanning hardware".into());
        }
        // Each type scans for its own hardware: before discovery answers there is none to ask.
        if self.plugins.discovering() { return Err("the device types are still being discovered; scan once they are in".into()); }
        let types: Vec<String> = self.catalog.devices().filter(|item| item.discoverable()).map(|item| item.type_id.clone()).collect();
        if types.is_empty() {
            let why: String = self.unavailable_families().iter().map(|(reason, families)| format!("; {}: {reason}", families.join(", "))).collect();
            return Err(format!("No installed device type can scan for hardware{why}"));
        }
        // Every scan is handed what the apparatus binds and touches none of it; the line names
        // those of a kind a scanned type binds (a serial scan passed over COM3).
        let bound = self.bound_resources(None);
        let excluded: Vec<String> = bound.iter().map(|(resource, _)| resource.clone()).collect();
        let kinds: BTreeSet<String> = types.iter().flat_map(|type_id| self.resource_kinds(type_id)).collect();
        let passed = bound.iter().filter_map(|(resource, role)| resource.split_once(':').filter(|(kind, _)| kinds.contains(*kind))
            .map(|(_, value)| format!("{value} ({role})"))).collect();
        self.scan = Some(Scan { request, asked: types.clone(), pending: types.clone(), queued: types, found: Vec::new(), reasons: Vec::new(), excluded, passed });
        self.ask_scans();
        Ok(None)
    }

    /// The kinds of resource a type binds (`serial` of `serial:{port}`), as its catalogue entry declares them.
    fn resource_kinds(&self, type_id: &str) -> BTreeSet<String> {
        self.catalog.get(type_id).into_iter().flat_map(|item| &item.resources)
            .filter_map(|template| template.split_once(':').map(|(kind, _)| kind.trim().to_lowercase())).collect()
    }

    /// Ask every type of the scan still queued that shares no resource kind with a type asked and
    /// not yet answered, nor with a queued type before it (so each kind's types go in the catalogue's order).
    fn ask_scans(&mut self) {
        let Some(scan) = self.scan.as_ref() else { return };
        let mut taken: BTreeSet<String> = scan.pending.iter().filter(|type_id| !scan.queued.contains(type_id))
            .flat_map(|type_id| self.resource_kinds(type_id)).collect();
        let mut asking: Vec<String> = Vec::new();
        for type_id in &scan.queued {
            let kinds = self.resource_kinds(type_id);
            if kinds.is_disjoint(&taken) { asking.push(type_id.clone()); }
            taken.extend(kinds);
        }
        let excluded = scan.excluded.clone();
        if let Some(scan) = self.scan.as_mut() { scan.queued.retain(|type_id| !asking.contains(type_id)); }
        for type_id in asking {
            let ticket = self.ticket(Ticket::Discover { type_id: type_id.clone() });
            self.plugins.discover(ticket, &type_id, &excluded);
        }
    }

    /// Every physical resource bound now, once each with the role that binds it: each draft row's,
    /// in operator order, then each live device's that holds them (opening, open, closing, or whose
    /// close failed). `except`: the row whose own are left out (the one being resolved).
    pub(crate) fn bound_resources(&self, except: Option<&str>) -> Vec<(String, String)> {
        let drafted = self.apparatus.draft.iter().map(|entry| (entry.instance_id.as_str(), entry.role.as_str(), self.resources_of(entry)));
        let loaded = self.devices.values().filter(|live| holds(live)).map(|live| (live.entry.instance_id.as_str(), live.entry.role.as_str(), live.resources.clone()));
        let mut bound: Vec<(String, String)> = Vec::new();
        for (_, role, resources) in drafted.chain(loaded).filter(|(id, ..)| Some(*id) != except) {
            for resource in resources { if !bound.iter().any(|(known, _)| *known == resource) { bound.push((resource, role.to_owned())); } }
        }
        bound
    }

    /// v2 _still_scanning: a scan, or a family still answering past its deadline, holds Init, Apply and
    /// another scan, and says so by name.
    fn not_scanning(&self) -> Result<(), String> {
        let mut families = self.scan.as_ref().map(|scan| scan.pending.clone()).unwrap_or_default();
        for family in self.plugins.scanning() { if !families.contains(&family) { families.push(family); } }
        if families.is_empty() { Ok(()) } else { Err(format!("hardware scan still running: {}", families.join(", "))) }
    }

    /// One type's scan answered: its finds (with their type) and what it could not ask.
    pub(crate) fn discovered(&mut self, type_id: &str, result: Result<Value, String>) {
        // A find may be of another type than the scan that found it (a pulse board another
        // computer publishes is a sequencer.hardware row).
        let parameters = |kind: &str, found: &Map<String, Value>| self.draft_parameters(kind, found);
        let mut finds = Vec::new();
        let mut reasons = Vec::new();
        match result {
            Ok(answer) => {
                for item in answer["found"].as_array().into_iter().flatten() {
                    let instance_id = match instance_id(item["instance_id"].as_str()) {
                        Ok(id) => id.to_owned(),
                        Err(reason) => { reasons.push(reason); continue; }
                    };
                    let role = item["role"].as_str().map(str::trim).filter(|role| !role.is_empty()).unwrap_or(&instance_id).to_owned();
                    let kind = item["type_id"].as_str().filter(|kind| self.catalog.get(kind).is_some_and(|item| item.is_device())).unwrap_or(type_id);
                    match parameters(kind, item["parameters"].as_object().unwrap_or(&Map::new())) {
                        Ok(parameters) => finds.push(Find {
                            entry: Entry { instance_id, role, type_id: kind.to_owned(), parameters, units: BTreeMap::new() },
                            note: item["note"].as_str().map(str::trim).filter(|note| !note.is_empty()).map(str::to_owned),
                        }),
                        Err(error) => reasons.push(error),
                    }
                }
                reasons.extend(answer["notes"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned));
            }
            Err(error) => reasons.push(error),
        }
        let Some(scan) = self.scan.as_mut() else { return };
        scan.pending.retain(|pending| pending != type_id);
        scan.found.extend(finds);
        // One line per reason, naming every family that gave it (two VISA scans on one empty bus say it once).
        for reason in reasons {
            match scan.reasons.iter_mut().find(|(known, _)| *known == reason) {
                Some((_, families)) => families.push(type_id.to_owned()),
                None => scan.reasons.push((reason, vec![type_id.to_owned()])),
            }
        }
        // Its resource kind is free again: the next type of that kind is asked.
        if !scan.pending.is_empty() { self.ask_scans(); return; }
        let mut scan = self.scan.take().expect("scan");
        // The families that did not load could not be asked: each says why (no plugin environment, a missing vendor runtime).
        for (reason, families) in self.unavailable_families() {
            match scan.reasons.iter_mut().find(|(known, _)| *known == reason) {
                Some((_, asked)) => for family in families { if !asked.contains(&family) { asked.push(family); } },
                None => scan.reasons.push((reason, families)),
            }
        }
        // Families in the catalogue's order, whichever answered first (v2 joined its threads in order).
        let rank = |family: &String| scan.asked.iter().position(|asked| asked == family).unwrap_or(usize::MAX);
        for (_, families) in &mut scan.reasons { families.sort_by_key(rank); }
        scan.reasons.sort_by_key(|(_, families)| families.first().map_or(usize::MAX, rank));
        scan.found.sort_by_key(|find| rank(&find.entry.type_id));
        let count = scan.found.len();
        let mut message = format!("discovered {count} device{}", if count == 1 { "" } else { "s" });
        for (reason, families) in &scan.reasons { message.push_str(&format!("; {}: {reason}", families.join(", "))); }
        if !scan.passed.is_empty() { message.push_str(&format!(" · passed over {}", scan.passed.join(", "))); }
        self.apparatus.discovered = scan.found;
        let severity = if scan.reasons.is_empty() { "task" } else { "warning" };
        // v2 discover's line on the status strip.
        self.report = (message.clone(), severity);
        self.replies.push((scan.request, Ok(json!({"found": count, "message": message, "severity": severity}))));
    }

    pub(crate) fn add_discovered(&mut self, id: &str) -> Result<Value, String> {
        // The row alone: the scan's note stays the scan's.
        let entry = self.apparatus.discovered.iter().find(|find| find.entry.instance_id == id).map(|find| find.entry.clone())
            .ok_or_else(|| format!("No discovered device {id:?}"))?;
        // v2's words for a device already there; a node's id is said as Add device says it.
        // A loaded device the draft dropped comes back as itself (Apply keeps it open).
        if self.apparatus.draft.iter().any(|item| item.instance_id == entry.instance_id || item.role == entry.role) {
            return Err(format!("{} is already configured", entry.role));
        }
        self.apparatus.draft.push(entry);
        Ok(json!({"device": id}))
    }

    /// Read an apparatus file off the owner turn: for `load_apparatus` (`request`), or again once
    /// discovery has answered (None: a file that is not there is no error then).
    pub(crate) fn read_apparatus_file(&mut self, path: &Path, request: Option<u64>) {
        let ticket = self.ticket(crate::Ticket::ApparatusRead { path: path.to_path_buf(), request });
        let path = path.to_path_buf();
        self.plugins.work(ticket, crate::Lane::Files, Box::new(move || {
            if request.is_none() && !path.is_file() { return Ok(Value::Null); }
            workspace::read_strict(&path, &what(&path))
        }));
    }

    /// Whether the apparatus file is read again once discovery answers: nothing applied or edited since.
    pub(crate) fn apparatus_rereadable(&self) -> bool { self.devices.is_empty() && !self.apparatus.edited() }

    /// The apparatus file read again after discovery: it replaces the draft if nothing was applied
    /// or edited meanwhile; else (or with no file) the draft is checked against the types.
    pub(crate) fn apparatus_reread(&mut self, path: &Path, read: Result<Value, String>) {
        if !self.apparatus_rereadable() || *path != self.apparatus.path || read.as_ref().is_ok_and(Value::is_null) { return self.draft_checked(); }
        self.notes.clear();
        if let Err(error) = self.apparatus_read(path, read) { self.notes.push(error); }
        self.say_new_notes();
    }

    /// The draft against the discovered types: what is not installed is said.
    pub(crate) fn draft_checked(&mut self) {
        for note in self.uninstalled_draft() { if !self.notes.contains(&note) { self.notes.push(note); } }
        self.say_new_notes();
    }

    /// Replace the draft from a `zlc.installation` file as read, entry by entry: a device
    /// entry v2 would refuse is left out with its reason and every other one loads.
    /// An unknown type is kept (it fails to open with its reason); a parameter the
    /// type no longer has is dropped, and a value its field refuses is left at its
    /// default, each with a note. The Devices@ line says all of it (v2 `_report`).
    pub(crate) fn apparatus_read(&mut self, path: &Path, read: Result<Value, String>) -> Result<Value, String> {
        let read = read.and_then(|document| self.read_apparatus(&document, path));
        let (draft, simulation, skipped, notes, lost) = match read {
            Ok(read) => read,
            // v2 load: a file that cannot be read leaves the draft as it was and says why; when it is
            // the draft's own file, the draft is not that file and Save does not replace it.
            Err(error) => {
                if path == self.apparatus.path { self.apparatus.unread = Some(format!("it could not be read: {error}")); }
                self.report = (format!("cannot read {}: {error}", file_name(path)), "error");
                return Err(error);
            }
        };
        let mut line = format!("{} from {}", counted(draft.len(), "device"), file_name(path));
        if !skipped.is_empty() { line += &format!(" · {} not loaded -- {}", skipped.len(), skipped.join("; ")); }
        if !notes.is_empty() { line += &format!(" · {}", notes.join("; ")); }
        self.report = (line, if skipped.is_empty() && notes.is_empty() { "task" } else { "warning" });
        self.notes.extend(skipped.iter().chain(&notes).cloned());
        self.apparatus.draft = draft;
        self.apparatus.simulation = simulation;
        self.apparatus.path = path.to_path_buf();
        self.apparatus.baseline = self.apparatus.tree();
        // Never written back with fewer devices or settings than the file has, unless asked to.
        let left = lost + skipped.len();
        self.apparatus.unread = (left > 0).then(|| format!("{left} of its devices or settings {} left out", if left == 1 { "was" } else { "were" }));
        Ok(json!({"path": path, "devices": self.apparatus.draft.len(), "skipped": skipped, "notes": notes}))
    }

    /// The draft and simulation a file holds, the entries left out (with why) and the notes.
    fn read_apparatus(&self, document: &Value, path: &Path) -> Result<(Vec<Entry>, Map<String, Value>, Vec<String>, Vec<String>, usize), String> {
        let object = document.as_object().ok_or("An apparatus file is a JSON object")?;
        if object.get("format").and_then(Value::as_str) != Some(FORMAT) { return Err(format!("{} is not a saved apparatus ({FORMAT})", path.display())); }
        let devices = object.get("devices").and_then(Value::as_array).ok_or("devices must be a list")?;
        let (mut draft, mut skipped, mut notes, mut lost) = (Vec::new(), Vec::new(), Vec::new(), 0);
        for key in object.keys().filter(|key| !["format", "simulation", "devices"].contains(&key.as_str())) {
            notes.push(format!("{key} is not part of an apparatus file; it was dropped"));
            lost += 1;
        }
        for (index, item) in devices.iter().enumerate() {
            match self.read_entry(item, &draft, &mut notes, &mut lost) {
                Ok(entry) => draft.push(entry),
                Err(reason) => skipped.push(format!("device {}: {reason}", index + 1)),
            }
        }
        let saved = match object.get("simulation") {
            None => Map::new(),
            Some(Value::Object(saved)) => saved.clone(),
            Some(_) => { notes.push("simulation must be an object; the simulation settings are at their defaults".into()); lost += 1; Map::new() }
        };
        let (simulation, refusals) = match self.catalog.configuration_schemas.get("simulation") {
            Some(fields) => fields::restore(fields, &saved)?,
            None => {
                if !saved.is_empty() && !self.plugins.discovering() {
                    notes.push("simulation configuration was kept; its declaring plugin is unavailable".into());
                }
                (saved, Vec::new())
            }
        };
        lost += refusals.len();
        notes.extend(refusals.into_iter().map(|refusal| format!("simulation: {refusal}; it is at its default")));
        Ok((draft, simulation, skipped, notes, lost))
    }

    /// One device entry as v2 `DeviceInstanceConfig.from_dict` reads it; Err says why it is left out.
    fn read_entry(&self, item: &Value, read: &[Entry], notes: &mut Vec<String>, lost: &mut usize) -> Result<Entry, String> {
        let entry = item.as_object().ok_or("a device entry is an object")?;
        let missing: Vec<&str> = ENTRY_KEYS.into_iter().filter(|key| !entry.contains_key(*key)).collect();
        if !missing.is_empty() { return Err(format!("a device entry has {}; this one has no {}", ENTRY_KEYS.join(", "), missing.join(", "))); }
        let instance_id = instance_id(entry["instance_id"].as_str())?.to_owned();
        let role = entry_text(entry["role"].as_str(), "role")?.to_owned();
        let type_id = entry_text(entry["type_id"].as_str(), "type_id")?.to_owned();
        let saved = entry["parameters"].as_object().ok_or_else(|| format!("{role}: device parameters must be an object"))?;
        if let Some(other) = read.iter().find(|other| other.instance_id == instance_id) { return Err(format!("{instance_id} is already used by device {}", other.role)); }
        if read.iter().any(|other| other.role == role) { return Err(format!("another device is already called {role}")); }
        let units = match entry.get(UNITS) {
            None => BTreeMap::new(),
            Some(Value::Object(units)) => units.iter().map(|(field, unit)| unit.as_str().map(str::trim).filter(|unit| !unit.is_empty())
                .map(|unit| (field.clone(), unit.to_owned())).ok_or_else(|| format!("{role}: the unit of {field} must be a spelling such as MHz")))
                .collect::<Result<_, _>>()?,
            Some(_) => return Err(format!("{role}: device units must be an object")),
        };
        for key in entry.keys().filter(|key| !ENTRY_KEYS.contains(&key.as_str()) && *key != UNITS) {
            notes.push(format!("{role}: {key} is not part of a device entry; it was dropped"));
            *lost += 1;
        }
        let parameters = match self.catalog.get(&type_id) {
            Some(descriptor) => {
                let (values, refusals) = fields::restore(&descriptor.parameters, saved).map_err(|error| format!("{role}: {error}"))?;
                for gone in saved.keys().filter(|key| !descriptor.parameters.iter().any(|field| &field.name == *key)) {
                    notes.push(format!("{role}: {gone} is no longer a {type_id} setting; it was dropped"));
                    *lost += 1;
                }
                *lost += refusals.len();
                notes.extend(refusals.into_iter().map(|refusal| format!("{role}: {refusal}; it is at its default")));
                values
            }
            // Discovery has not answered yet: whether the type is installed is not known (refresh_catalog reads again).
            None if self.plugins.discovering() => saved.clone(),
            None => { notes.push(self.not_installed(&format!("{role}: device type {type_id} is not installed"), &type_id)); saved.clone() }
        };
        Ok(Entry { instance_id, role, type_id, parameters, units })
    }

    /// Write the apparatus as it stands now, off the owner turn; `apparatus_saved` applies it.
    pub(crate) fn save_apparatus(&mut self, path: &Path, replace_unread: bool, request: u64) -> Result<(), String> {
        let roles: BTreeSet<&str> = self.apparatus.draft.iter().map(|entry| entry.role.as_str()).collect();
        if roles.len() != self.apparatus.draft.len() { return Err("Two devices have the same name; rename one before saving".into()); }
        // v2: a draft not read from its file goes to another file, or replaces it only when the operator says so.
        let unread = self.apparatus.unread.clone().filter(|_| path == self.apparatus.path && !replace_unread);
        let tree = self.apparatus.tree();
        let ticket = self.ticket(crate::Ticket::ApparatusSaved { path: path.to_path_buf(), tree: tree.clone(), request });
        let path = path.to_path_buf();
        self.plugins.work(ticket, crate::Lane::Files, Box::new(move || {
            if let Some(why) = unread.filter(|_| path.is_file()) {
                return Err(format!("{} was not read in full ({why}); save it under another name, or replace it (what was left out is lost)", file_name(&path)));
            }
            workspace::write_readable(&path, &tree).map(|_| Value::Null)
        }));
        Ok(())
    }

    /// The apparatus was written as `tree`: that file is now what it is.
    pub(crate) fn apparatus_saved(&mut self, path: &Path, tree: Value, written: Result<Value, String>) -> Result<Value, String> {
        written?;
        self.apparatus.path = path.to_path_buf();
        self.apparatus.baseline = tree;
        self.apparatus.unread = None;
        self.report = (format!("saved {} to {}", counted(self.apparatus.draft.len(), "device"), file_name(path)), "task");
        Ok(json!({"path": path}))
    }

    fn simulated(&self, type_id: &str) -> bool {
        self.catalog.get(type_id).is_some_and(|item| item.simulation)
    }

    /// The instrument a row names (its type's identity over its settings), if its type says.
    fn identity_of(&self, entry: &Entry) -> Option<String> {
        let template = &self.catalog.get(&entry.type_id)?.identity;
        (!template.is_empty()).then(|| expand(template, &entry.parameters).to_lowercase())
    }

    /// The resources a row binds as it stands (its type's over its settings; a blank one not yet).
    pub(crate) fn resources_of(&self, entry: &Entry) -> Vec<String> {
        self.catalog.get(&entry.type_id).into_iter().flat_map(|item| &item.resources).filter_map(|template| resource(template, &entry.parameters)).collect()
    }

    /// A row of a type that resolves, with a resource still blank: Init finds it before the row opens.
    fn needs_resolving(&self, entry: &Entry) -> bool {
        self.catalog.get(&entry.type_id).is_some_and(|item| item.resolvable() && item.resources.iter().any(|template| resource(template, &entry.parameters).is_none()))
    }

    /// The settings a row's serial ports are written in (`port` of `serial:{port}`), when its type resolves them.
    fn serial_fields(&self, entry: &Entry) -> Vec<String> {
        let Some(item) = self.catalog.get(&entry.type_id).filter(|item| item.resolvable()) else { return Vec::new() };
        item.resources.iter().filter_map(|template| template.trim().strip_prefix("serial:")?.trim().strip_prefix('{')?.strip_suffix('}').map(str::to_owned)).collect()
    }

    /// A row waiting to be found as its resolve is asked about it: as it stands, or, looked for
    /// again, without the serial ports it named.
    fn sought(&self, live: &Live) -> Entry {
        let mut entry = live.entry.clone();
        if live.stale.is_some() { for field in self.serial_fields(&entry) { entry.parameters.insert(field, json!("")); } }
        entry
    }

    /// A row whose open failed because the serial port it names cannot be used at all (`STALE_PORT`):
    /// that port is a record of an earlier find, not where the device is now, so Init looks for the
    /// device again with its type's own resolve, over the ports there are -- once: an open of what a
    /// resolve found is not looked for again. A port another program holds is not looked past.
    fn look_again(&mut self, id: &str, error: &str) -> bool {
        let Some(live) = self.devices.get(id).filter(|live| live.state == LiveState::Opening && !live.resolved && !live.resolving) else { return false };
        if !error.starts_with(STALE_PORT) || self.serial_fields(&live.entry).is_empty() { return false; }
        let live = self.devices.get_mut(id).expect("opening");
        say_device("device_failed", &live.entry, json!({"phase": "open", "ms": ms_since(live.asked.take()), "error": error, "looking_again": true}));
        (live.resolving, live.stale, live.asked) = (true, Some(error.to_owned()), Some(std::time::Instant::now()));
        self.log_device(id, &format!("open failed: {error}"));
        self.log_device(id, "looking for it again on the serial ports there are");
        self.next_resolution();
        true
    }

    /// Why row `id` may not bind what it names, if it may not (v2's broker: one physical thing,
    /// one row). The rows open in the operator's order, so of two naming one the later is
    /// refused, and so is a row naming one a loaded device holds, before it is opened (opening
    /// takes it): the instrument a loaded device is, or a resource an earlier row or a loaded device binds.
    fn bound(&self, id: &str, identity: Option<&str>, resources: &[String]) -> Option<String> {
        let loaded = || self.devices.values().filter(move |other| other.entry.instance_id != id && holds(other));
        if let Some(identity) = identity {
            if let Some(other) = loaded().find(|other| other.identity.as_deref() == Some(identity)) {
                return Some(format!("RuntimeError: physical device '{identity}' is already bound (to {})", other.entry.role));
            }
        }
        let binders: Vec<(&str, Vec<String>)> = self.apparatus.draft.iter().take_while(|entry| entry.instance_id != id)
            .map(|entry| (entry.role.as_str(), self.resources_of(entry))).chain(loaded().map(|other| (other.entry.role.as_str(), other.resources.clone()))).collect();
        resources.iter().find_map(|resource| binders.iter().find(|(_, bound)| bound.contains(resource))
            .map(|(role, _)| format!("RuntimeError: {resource} is already bound (to {role})")))
    }

    pub(crate) fn open_entry(&mut self, entry: Entry) { self.open_with(entry, None) }

    /// Open a row. `this_open`: none, a row with a resource still blank is found first (Init's
    /// resolve phase); else it was, and opens now with these values over its own for this open only
    /// (what a resolve that found nothing opens with): the live device stays the row as it stands.
    fn open_with(&mut self, row: Entry, this_open: Option<Map<String, Value>>) {
        let resolve = this_open.is_none();
        let mut entry = row.clone();
        entry.parameters.extend(this_open.unwrap_or_default());
        let context = if self.simulated(&entry.type_id) { json!({"simulation": self.apparatus.simulation}) } else { json!({}) };
        let complete = self.catalog.get(&entry.type_id).map(|item| fields::project_values(&item.parameters, &entry.parameters, true));
        // What it is opened with: its settings as its type completes them (defaults filled in), else as written.
        let used = match &complete { Some(Ok((values, _))) => values.clone(), _ => entry.parameters.clone() };
        let id = entry.instance_id.clone();
        let failure = match (self.catalog.get(&entry.type_id), complete) {
            (None, _) => Some({
                let words = format!("{} is not installed", entry.type_id);
                let why = self.not_installed(&words, &entry.type_id);
                if why == words { format!("{words} (see the plugins that failed to load)") } else { why }
            }),
            // v2: the factory's projection raised it, and _outcome names its type.
            (_, Some(Err(error))) => Some(format!("ValueError: {error}")),
            _ => None,
        };
        // Found before it opens, one row at a time in the operator's order (two resolvers never probe
        // at once); every other row opens now, beside it: no resolver touches a bound resource.
        let resolving = failure.is_none() && resolve && self.needs_resolving(&entry);
        // A row being found names no instrument yet (its identity may be over the blank) and is checked once found.
        let (identity, resources) = ((!resolving).then(|| self.identity_of(&entry)).flatten(), self.resources_of(&entry));
        let failure = failure.or_else(|| (!resolving).then(|| self.bound(&id, identity.as_deref(), &resources)).flatten());
        let state = if failure.is_some() { LiveState::Failed } else { LiveState::Opening };
        let mut facts = json!({"parameters": zlc_core::journal::redacted(&Value::Object(used))});
        if let Some(simulation) = context.get("simulation") { facts["simulation"] = zlc_core::journal::redacted(simulation); }
        if resolving {
            say_device("device_resolving", &entry, facts);
        } else {
            // The how-many-th open of this instance in this process: a second is a retry or a change.
            let attempt = self.device_opens.entry(id.clone()).or_default();
            *attempt += 1;
            facts["attempt"] = json!(*attempt);
            if let Some(error) = &failure { facts["outcome"] = json!("failed"); facts["error"] = json!(error); }
            say_device("device_open", &entry, facts);
        }
        if failure.is_none() && !resolving { self.plugins.open(&id, &entry.type_id, &Value::Object(entry.parameters.clone()), &context); }
        if let Some(error) = &failure { self.log_device(&id, &format!("not opened: {error}")); }
        let units = row.units.clone();
        self.devices.insert(id, Live { entry: row, state, error: failure, lost: false, reconnecting: false, working_point: Value::Null, fields: None, fields_ticket: None, close_pending: false, close_failed: false, reopen: None,
            risk: None, units, descriptor: None, published: false, identity, resources, resolving, resolved: !resolve, stale: None, asked: Some(std::time::Instant::now()),
            serial_faults: Vec::new() });
        if resolving { self.next_resolution(); }
    }

    /// Ask the next row waiting to be found, in operator order, once none is in flight. It is
    /// handed every resource bound now but its own, and touches none of them; a row looked for
    /// again goes without the serial ports it named, which are what it is to find.
    fn next_resolution(&mut self) {
        if self.resolution.is_some() { return; }
        let order = |id: &String| self.apparatus.draft.iter().position(|entry| entry.instance_id == *id).unwrap_or(usize::MAX);
        let Some(id) = self.devices.iter().filter(|(_, live)| live.resolving).map(|(id, _)| id.clone()).min_by_key(order) else { return };
        let excluded: Vec<String> = self.bound_resources(Some(&id)).into_iter().map(|(resource, _)| resource).collect();
        let entry = self.sought(&self.devices[&id]);
        let ticket = self.ticket(Ticket::Resolve { device: id.clone() });
        self.resolution = Some((ticket, Some(id.clone())));
        self.plugins.resolve(ticket, &id, &entry.type_id, &Value::Object(entry.parameters), &excluded);
    }

    /// A row's resolve answered `{found, this_open, note}`: what it found is pinned into the
    /// apparatus (which then reads unsaved) and the row opens with it, through the checks any row
    /// meets, and with `this_open` over it for this open only (a search that found nothing never
    /// erases what the row had); an error fails the row with its words -- after the open failure
    /// that sent it to be looked for again, if one did. The row's log says which: `found: ...` or
    /// `not found: ...`. A row that stopped waiting meanwhile (shut down, closed, taken out by
    /// Apply) is answered by nobody. Then the next is asked.
    pub(crate) fn resolved(&mut self, ticket: u64, id: &str, result: Result<Value, String>) {
        if self.resolution.as_ref().map(|(asked, _)| *asked) != Some(ticket) { return; }
        let row = self.resolution.take().and_then(|(_, row)| row);
        if row.as_deref() == Some(id) && self.devices.get(id).is_some_and(|live| live.resolving) {
            let mut live = self.devices.remove(id).expect("waiting");
            match result.and_then(|answer| self.pin(&live.entry, &answer)) {
                Ok(Pinned { row, this_open, found, line }) => {
                    let line = match (&live.stale, line) {
                        (Some(stale), line) => Some(format!("{}; looked again: {}", port_failure(stale),
                                                            line.as_deref().unwrap_or(if found { "found" } else { "nothing found" }))),
                        (None, line) => line,
                    };
                    say_device("device_resolved", &row, json!({"ms": ms_since(live.asked), "found": found, "note": line}));
                    if let Some(line) = line {
                        self.log_device(id, &format!("{}: {line}", if found { "found" } else { "not found" }));
                        self.found.push(format!("{}: {line}", row.role));
                    }
                    self.open_with(row, Some(this_open));
                    // What its search met is this open's too (a refused UART it then opened without).
                    if let Some(opened) = self.devices.get_mut(id) { opened.serial_faults = live.serial_faults; }
                }
                Err(error) => {
                    let error = match &live.stale { Some(stale) => format!("{stale}; looked again: {error}"), None => error };
                    say_device("device_failed", &live.entry, json!({"phase": "resolve", "ms": ms_since(live.asked), "error": error}));
                    self.log_device(id, &format!("not found: {error}"));
                    (live.state, live.error, live.resolving) = (LiveState::Failed, Some(error), false);
                    self.devices.insert(id.to_owned(), live);
                }
            }
        }
        self.next_resolution();
        self.settle();
    }

    /// What a resolve's answer comes to for `entry`, the row it was asked about. The values it
    /// `found` are the row's from now on: written into the draft row while that is still what was
    /// resolved (an edit the operator made meanwhile is theirs and stays); values the row already has
    /// change nothing. Its `this_open` values are what this open uses over the row's and nothing
    /// more: a search that found nothing leaves the row's values as they were, and says the ones
    /// this open passes by.
    fn pin(&mut self, entry: &Entry, answer: &Value) -> Result<Pinned, String> {
        let found = answer["found"].as_object().cloned().unwrap_or_default();
        let this_open = answer["this_open"].as_object().cloned().unwrap_or_default();
        let note = answer["note"].as_str().map(str::trim).filter(|note| !note.is_empty()).map(str::to_owned);
        let passed_by: Vec<String> = this_open.iter().filter_map(|(name, value)| {
            let had = found.get(name).or_else(|| entry.parameters.get(name)).filter(|had| *had != value)?;
            let had = had.as_str().map_or_else(|| had.to_string(), |text| text.trim().to_owned());
            (!had.is_empty()).then(|| format!("{} {had}", self.field_words(&entry.type_id, name)))
        }).collect();
        let mut merged = entry.parameters.clone();
        merged.extend(found.clone());
        let (row, written) = if merged == entry.parameters { (entry.clone(), None) } else {
            let pinned = Entry { parameters: self.draft_parameters(&entry.type_id, &merged).map_err(|error| format!("ValueError: {error}"))?, ..entry.clone() };
            let row = self.apparatus.draft.iter_mut().find(|row| **row == *entry);
            let written = if let Some(row) = row { row.parameters = pinned.parameters.clone(); "written into the apparatus -- Save to keep it" }
                          else { "not written into the apparatus (its row was edited meanwhile)" };
            (pinned, Some(written.to_owned()))
        };
        let mut line = [note, written].into_iter().flatten().collect::<Vec<_>>().join(", ");
        if !passed_by.is_empty() {
            if !line.is_empty() { line.push_str("; "); }
            line.push_str(&format!("the apparatus keeps {}", passed_by.join(", ")));
        }
        Ok(Pinned { row, this_open, found: !found.is_empty(), line: Some(line).filter(|line| !line.is_empty()) })
    }

    /// What a row waiting to be found leaves blank, in words: the field its first blank resource names.
    fn blank_field(&self, entry: &Entry) -> Option<String> {
        let item = self.catalog.get(&entry.type_id)?;
        let template = item.resources.iter().find(|template| resource(template, &entry.parameters).is_none())?;
        Some(self.field_words(&entry.type_id, template.split_once('{')?.1.split_once('}')?.0))
    }

    /// A setting of a type in words, as a line says it mid-sentence: its label without its unit.
    fn field_words(&self, type_id: &str, name: &str) -> String {
        let field = self.catalog.get(type_id).and_then(|item| item.parameters.iter().find(|field| field.name == name));
        let label = field.map_or(name, |field| field.label.split(" (").next().unwrap_or(&field.label));
        // "Serial port" reads "serial port" mid-line; "UART port" stays.
        if label.chars().nth(1).is_some_and(char::is_lowercase) { label.to_lowercase() } else { label.to_owned() }
    }

    /// The type a live instance is: the one it opened as, else its row's.
    pub(crate) fn live_type<'a>(&'a self, live: &'a Live) -> Option<&'a crate::TypeDescriptor> {
        live.descriptor.as_ref().or_else(|| self.catalog.get(&live.entry.type_id))
    }

    /// Why a published device cannot change here now (v2: publication is a claim).
    fn refuse_published(&self, ids: &[&str]) -> Result<(), String> {
        match ids.iter().find(|id| self.devices.get(**id).is_some_and(|live| live.published)) {
            Some(id) => Err(format!("{}: {PUBLISHED}", self.device_role(id))),
            None => Ok(()),
        }
    }

    /// Remote on/off (v2 Device Manager `toggle_remote`): hand an open device to
    /// another bench computer, or take it back. Its runs and controls here wait.
    pub(crate) fn publish_device(&mut self, id: &str, published: bool, request: u64) -> Result<(), String> {
        // v2 toggle_remote's refusals, in its words.
        if self.devices.values().all(|live| live.state != LiveState::Open) { return Err("initialize devices before publishing one".into()); }
        let live = self.devices.get(id).filter(|live| live.state == LiveState::Open && !live.close_pending)
            .ok_or_else(|| format!("no loaded device '{id}'"))?;
        if published {
            if live.published { return Err(format!("{} is already published", live.entry.role)); }
            if live.descriptor.is_some() { return Err(format!("{}: this device already comes from the bench fabric -- publish it on the machine that owns it", live.entry.role)); }
            if live.lost { return Err(format!("{}: not published -- its instrument is disconnected", live.entry.role)); }
            // v2: publication is a command claim, refused while any run or outside driver uses the device.
            let users = self.device_use(id).users();
            if !users.is_empty() { return Err(format!("{}: not published -- {}", live.entry.role, in_use(&users))); }
        } else if !live.published { return Err(format!("{} is not published", live.entry.role)); }
        let role = live.entry.role.clone();
        let ticket = self.ticket(Ticket::Publish { device: id.to_owned(), published, request });
        if !published { self.report = (format!("{role}: withdrawing from the bench fabric"), "task"); }
        self.plugins.publish(ticket, id, &role, published);
        Ok(())
    }

    pub(crate) fn published(&mut self, id: &str, published: bool, request: u64, result: Result<Value, String>) {
        if let Ok(answer) = &result {
            if let Some(live) = self.devices.get_mut(id) {
                live.published = published;
                // Its Control here would go on looking editable over a Current nobody re-reads.
                live.fields = None;
                live.risk = None;
            }
            // v2 toggle_remote's lines.
            let role = self.device_role(id);
            self.report = (if published { format!("{role}: published on the bench fabric (port {})", answer["port"]) }
                           else { format!("{role}: withdrawn from the bench fabric") }, "task");
        }
        self.replies.push((request, result.map(|answer| json!({"device": id, "published": published, "fabric": answer}))));
    }

    /// Init / Apply: reconcile the live instances to the draft.
    pub(crate) fn apply_devices(&mut self, host: &mut dyn Host) -> Result<Value, String> {
        // A scan still talking to a bus is not interrupted by opening what is on it (v2 _still_scanning).
        self.not_scanning()?;
        // Before discovery answers, every plugin device would fail as not installed.
        if self.plugins.discovering() { return Err("the device types are still being discovered; Init once they are in".into()); }
        self.not_restarting()?;
        // v2: Init starts a session; with one running it is an Apply.
        let kind = if self.devices.is_empty() { Settling::Init } else { Settling::Apply };
        // v2 InstallationConfig: two devices of one name are not a configuration that opens.
        let mut roles: Vec<&str> = self.apparatus.draft.iter().map(|entry| entry.role.as_str()).collect();
        roles.sort_unstable();
        let mut twice: Vec<&str> = roles.windows(2).filter(|pair| pair[0] == pair[1]).map(|pair| pair[0]).collect();
        twice.dedup();
        if !twice.is_empty() {
            let error = format!("this apparatus cannot be {}: duplicate device role: [{}]", if kind == Settling::Init { "initialized" } else { "applied" },
                                twice.iter().map(|role| format!("'{role}'")).collect::<Vec<_>>().join(", "));
            self.report = (error.clone(), "error");
            return Err(error);
        }
        // What changes, decided before anything is touched.
        let mut closing = Vec::new();
        let mut reopened = Vec::new();
        let simulation_changed = self.applied_simulation.as_ref().is_some_and(|applied| *applied != self.apparatus.simulation);
        for (live_id, live) in &self.devices {
            let wanted = self.apparatus.draft.iter().find(|entry| entry.instance_id == *live_id).cloned();
            // A published device is the other computer's: no rebuild or close of it here.
            let changes = wanted.as_ref().is_none_or(|entry| entry.type_id != live.entry.type_id || entry.parameters != live.entry.parameters);
            if live.published && changes { return Err(format!("{}: {PUBLISHED}", live.entry.role)); }
            match wanted {
                None => closing.push((live_id.clone(), None)),
                Some(_) if live.state == LiveState::Failed && !live.close_failed => reopened.push(live_id.clone()),
                Some(entry) if entry.type_id != live.entry.type_id || entry.parameters != live.entry.parameters
                    || live.close_failed || (simulation_changed && self.simulated(&entry.type_id)) => closing.push((live_id.clone(), Some(entry))),
                Some(_) => {}
            }
        }
        // v2 _prepare_session_reconcile: a device driven outside the workbench (the Pulse Editor
        // playing it) refuses the change before anything stops or closes.
        let mut outside: Vec<String> = Vec::new();
        for user in closing.iter().filter_map(|(id, _)| self.device_use(id).outside) { if !outside.contains(&user) { outside.push(user); } }
        if !outside.is_empty() {
            let error = format!("device changes did not apply: {}", in_use(&outside));
            self.report = (error.clone(), "error");
            return Err(error);
        }
        // A name or a kept unit changes nothing the device holds: the open one takes it as it stands.
        for entry in &self.apparatus.draft {
            if let Some(live) = self.devices.get_mut(&entry.instance_id) {
                for (field, unit) in &entry.units { if live.entry.units.get(field) != Some(unit) { live.units.insert(field.clone(), unit.clone()); } }
                live.entry.role = entry.role.clone();
                live.entry.units = entry.units.clone();
            }
        }
        for id in &reopened { self.devices.remove(id); }
        self.found.clear();
        let opening: Vec<Entry> = self.apparatus.draft.iter().filter(|entry| !self.devices.contains_key(&entry.instance_id)).cloned().collect();
        let opened: Vec<String> = opening.iter().map(|entry| entry.instance_id.clone()).collect();
        // What this Init or Apply sets out to do, before any of it: rows opened (of them, the ones that
        // failed before, `retrying`), rows closed (`reopening`: to open again as they now stand).
        zlc_core::journal::lifecycle("workbench", "devices_apply", json!({"kind": if kind == Settling::Init { "init" } else { "apply" },
            "opening": opened, "retrying": reopened, "closing": closing.iter().filter(|(_, entry)| entry.is_none()).map(|(id, _)| id).collect::<Vec<_>>(),
            "reopening": closing.iter().filter(|(_, entry)| entry.is_some()).map(|(id, _)| id).collect::<Vec<_>>(),
            "simulation_changed": simulation_changed}));
        // Opened in the operator's order: of two rows naming one instrument the later is refused.
        for entry in opening { if !self.devices.contains_key(&entry.instance_id) { self.open_entry(entry); } }
        let stopped = self.close_instances(closing.clone(), host);
        self.applied_simulation = Some(self.apparatus.simulation.clone());
        self.settling = Some(kind);
        self.settling_since = Some(std::time::Instant::now());
        self.settle();
        self.bench_changed(host);
        Ok(json!({"opening": opened, "closing": closing.iter().map(|(id, _)| id).collect::<Vec<_>>(), "stopping": stopped}))
    }

    /// What ends when its time is up: a device change (whether one did), a client's reply.
    pub fn poll(&mut self, now: std::time::Instant, host: &mut dyn Host) -> bool {
        let given_up = self.maintenance_over(now);
        self.tell_outcomes(now, host);
        given_up
    }

    /// v2's device maintenance waits 30 s for the runs it stopped: a device still held then
    /// is left as it is, the change not applied, and the line says who it waited for.
    fn maintenance_over(&mut self, now: std::time::Instant) -> bool {
        let Some(since) = self.settling_since else { return false };
        if now.duration_since(since) < MAINTENANCE_WAIT || !matches!(self.settling, Some(Settling::Apply | Settling::Close(_) | Settling::Restart { .. })) { return false; }
        let held: Vec<String> = self.devices.iter().filter(|(id, live)| live.close_pending && !self.claiming_nodes(id).is_empty())
            .map(|(id, _)| id.clone()).collect();
        if held.is_empty() { return false; }
        let mut waiting: Vec<String> = Vec::new();
        for id in &held {
            for claim in self.claims_on(id) { if !waiting.contains(&claim.node_name) { waiting.push(claim.node_name); } }
            if let Some(live) = self.devices.get_mut(id) { live.close_pending = false; live.reopen = None; }
        }
        self.settling = None;
        self.settling_since = None;
        self.report = (format!("device changes did not apply: device maintenance still waits for {}", waiting.join(", ")), "error");
        true
    }

    /// Close instances after the runs that claim them stop; returns the nodes stopped.
    pub(crate) fn close_instances(&mut self, closing: Vec<(String, Option<Entry>)>, host: &mut dyn Host) -> Vec<String> {
        let mut stopped = BTreeSet::new();
        for (id, reopen) in closing {
            self.cancel_device_starts(&id, "a required device is being changed");
            for node in self.claiming_nodes(&id) { stopped.insert(node); }
            if let Some(live) = self.devices.get_mut(&id) { live.close_pending = true; live.reopen = reopen; }
        }
        for node in &stopped { let _ = self.stop_node(node, host); }
        self.close_released();
        stopped.into_iter().collect()
    }

    /// Close every pending instance no run holds any more.
    pub(crate) fn close_released(&mut self) {
        let ready: Vec<String> = self.devices.iter()
            .filter(|(id, live)| live.close_pending && live.state != LiveState::Closing && self.claiming_nodes(id).is_empty())
            .map(|(id, _)| id.clone()).collect();
        for id in ready {
            let live = self.devices.get_mut(&id).unwrap();
            live.close_pending = false;
            // A row still waiting to be found opened nothing: it goes at once, and its resolve's answer is nobody's.
            if live.resolving {
                let reopen = self.devices.remove(&id).and_then(|live| live.reopen);
                if let Some(asked) = self.resolution.as_mut().filter(|asked| asked.1.as_deref() == Some(id.as_str())) { asked.1 = None; }
                if let Some(entry) = reopen { self.open_entry(entry); }
                continue;
            }
            live.state = LiveState::Closing;
            live.asked = Some(std::time::Instant::now());
            say_device("device_close", &live.entry, json!({"reopening": live.reopen.is_some()}));
            self.plugins.close(&id);
        }
    }

    pub(crate) fn close_device(&mut self, id: &str, host: &mut dyn Host) -> Result<Value, String> {
        if !self.devices.contains_key(id) { return Err(format!("{id} is not open")); }
        self.refuse_published(&[id])?;
        if let Some(user) = self.device_use(id).outside {
            let error = format!("device changes did not apply: {}", in_use(&[user]));
            self.report = (error.clone(), "error");
            return Err(error);
        }
        zlc_core::journal::lifecycle("workbench", "devices_apply", json!({"kind": "close", "closing": [id]}));
        let stopped = self.close_instances(vec![(id.to_owned(), None)], host);
        self.settling = Some(Settling::Close(id.to_owned()));
        self.settling_since = Some(std::time::Instant::now());
        self.settle();
        Ok(json!({"device": id, "stopping": stopped}))
    }

    pub(crate) fn shut_down_devices(&mut self, host: &mut dyn Host) -> Result<Value, String> {
        let nodes: Vec<String> = self.nodes.iter().map(|node| node.id.clone()).collect();
        for node in &nodes { let _ = self.stop_node(node, host); }
        let all: Vec<_> = self.devices.keys().map(|id| (id.clone(), None)).collect();
        zlc_core::journal::lifecycle("workbench", "devices_apply", json!({"kind": "shutdown", "closing": all.iter().map(|(id, _)| id).collect::<Vec<_>>()}));
        self.close_instances(all, host);
        self.settling = Some(Settling::Shutdown);
        self.settle();
        Ok(json!({"closing": self.devices.keys().collect::<Vec<_>>()}))
    }

    pub(crate) fn device_opened(&mut self, id: &str, mut working_point: Value) -> bool {
        let Some(live) = self.devices.get(id).filter(|live| live.state != LiveState::Failed) else { return false };
        // What its open says for the Init or Apply line (`note`): the local board came up over JTAG under Auto.
        if let Some(note) = working_point["note"].as_str().map(str::trim).filter(|note| !note.is_empty()) {
            self.found.push(format!("{}: {note}", live.entry.role));
        }
        let Some(live) = self.devices.get_mut(id) else { return false };
        // `ms`: the device's own open, as its opener timed it; `since_asked_ms`: from the ask to now, its
        // wait for a process or an earlier close and this loop's turn besides.
        let open_ms = working_point.as_object_mut().and_then(|point| point.remove(crate::OPEN_MS));
        let away = working_point.as_object_mut().and_then(|point| point.remove(crate::AWAY)).and_then(|reason| reason.as_str().map(str::to_owned));
        // What the device says of itself, when its type says it (`device_info`); a remote one's publisher type.
        say_device("device_opened", &live.entry, json!({"ms": open_ms, "since_asked_ms": ms_since(live.asked.take()), "device_info": working_point.get("device_info"),
            "served_as": working_point.get("descriptor").and_then(|descriptor| descriptor.get("type_id"))}));
        if live.state == LiveState::Opening { live.state = LiveState::Open; }
        live.error = None;
        live.lost = false;
        // A device another computer publishes is the type it is there.
        live.descriptor = working_point.get("descriptor").and_then(|descriptor| serde_json::from_value(descriptor.clone()).ok());
        live.working_point = working_point;
        self.settle();
        // The computer that publishes it cannot reach its instrument now.
        if let Some(error) = away { self.device_disconnected(id, "open", &error); }
        true
    }

    /// The line an Init, Apply, Close or shut down leaves once nothing is opening
    /// or closing any more (v2 _session_ready, _reconcile_active and shutdown finished).
    pub(crate) fn settle(&mut self) {
        let Some(kind) = self.settling.clone() else { return };
        if self.devices.values().any(|live| matches!(live.state, LiveState::Opening | LiveState::Closing) || live.close_pending) { return; }
        self.settling = None;
        self.settling_since = None;
        // In the apparatus's order, as v2's session lists them.
        let mut ordered: Vec<&Live> = self.apparatus.draft.iter().filter_map(|entry| self.devices.get(&entry.instance_id)).collect();
        ordered.extend(self.devices.values().filter(|live| !self.apparatus.draft.iter().any(|entry| entry.instance_id == live.entry.instance_id)));
        let open: Vec<&str> = ordered.iter().filter(|live| live.state == LiveState::Open).map(|live| live.entry.role.as_str()).collect();
        let failed: Vec<String> = ordered.iter().filter(|live| live.state == LiveState::Failed)
            .map(|live| format!("{}: {}", live.entry.role, live.error.as_deref().unwrap_or("did not start"))).collect();
        let loaded = counted(open.len(), "device");
        let found = std::mem::take(&mut self.found);
        let mut text = match &kind {
            Settling::Shutdown => {
                self.report = if failed.is_empty() { ("devices shut down".into(), "task") }
                    else { (format!("devices did not shut down: {}", failed.join("; ")), "error") };
                zlc_core::journal::lifecycle("workbench", "devices_settled", json!({"kind": "shutdown", "line": self.report.0}));
                return;
            }
            Settling::Init if open.is_empty() => format!("{loaded} initialized"),
            Settling::Init => format!("{loaded} initialized: {}", open.join(", ")),
            Settling::Apply => format!("device changes applied · {loaded} loaded"),
            Settling::Close(id) if self.devices.get(id).is_some_and(|live| live.close_failed) => format!("{} could not be closed", self.device_role(id)),
            Settling::Close(id) => format!("{} closed · {loaded} loaded", self.device_role(id)),
            Settling::Restart { device, port } if self.devices.get(device).is_some_and(|live| live.state == LiveState::Open) =>
                format!("{port}'s USB device restarted · {} opened again · {loaded} loaded", self.device_role(device)),
            Settling::Restart { port, .. } => format!("{port}'s USB device restarted · {loaded} loaded"),
            Settling::Reopen(ids) => format!("{} opened again: their plugin process was ended to release a device that did not answer · {loaded} loaded",
                ids.iter().map(|id| self.device_role(id)).collect::<Vec<_>>().join(", ")),
        };
        // v2 _outcome: each failure's reason on the line; then what a resolve found (a port now in the apparatus).
        if !failed.is_empty() { text += &format!(" · {} failed -- {}", failed.len(), failed.join("; ")); }
        for line in &found { text += &format!(" · {line}"); }
        let kind = match kind { Settling::Init => "init", Settling::Apply => "apply", Settling::Close(_) => "close", Settling::Shutdown => "shutdown",
                                Settling::Restart { .. } => "restart", Settling::Reopen(_) => "displaced" };
        // The line the Device Manager shows once it is all done, and which rows stand open.
        zlc_core::journal::lifecycle("workbench", "devices_settled", json!({"kind": kind, "line": text, "open": open}));
        self.report = (text, if failed.is_empty() { "task" } else { "warning" });
    }

    /// Row `id`, lost because its plugin process was ended to release another device that did not
    /// answer, opens again as it was opened (not as the draft may stand since): Apply's retry of a
    /// failed row, done at once. False when it is not such a row (closed or closing meanwhile).
    pub(crate) fn reopen_displaced(&mut self, id: &str) -> bool {
        let Some(live) = self.devices.get(id).filter(|live| live.state == LiveState::Failed && !live.close_failed && !live.close_pending) else { return false };
        let entry = live.entry.clone();
        zlc_core::journal::lifecycle("workbench", "devices_apply", json!({"kind": "displaced", "retrying": [id]}));
        self.devices.remove(id);
        self.open_entry(entry);
        match &mut self.settling {
            Some(Settling::Reopen(ids)) => ids.push(id.to_owned()),
            Some(_) => {}
            None => {
                self.found.clear();
                self.settling = Some(Settling::Reopen(vec![id.to_owned()]));
                self.settling_since = Some(std::time::Instant::now());
            }
        }
        self.settle();
        true
    }

    /// Its open failed or it was lost: said in the journal and in its own log. A row whose named
    /// serial port cannot be used at all is looked for again first (`look_again`), and is still opening.
    pub(crate) fn device_failed(&mut self, id: &str, error: String) -> bool {
        if self.look_again(id, &error) { return false; }
        let Some(live) = self.devices.get_mut(id) else { return false };
        // `open`: it did not open; `lost`: it was open (or closing) and its process or link went.
        let phase = if live.state == LiveState::Opening { "open" } else { "lost" };
        say_device("device_failed", &live.entry, json!({"phase": phase, "ms": ms_since(live.asked.take()), "error": error}));
        let said = if phase == "open" { format!("open failed: {error}") } else { format!("lost: {error}") };
        self.log_device(id, &said);
        let Some(live) = self.devices.get_mut(id) else { return false };
        // An open device lost (its process, or the computer that publishes it) is said at once;
        // one that failed to open is said by the Init or Apply it belongs to.
        if live.state == LiveState::Open { self.report = (format!("{} lost: {error}", live.entry.role), "error"); }
        live.state = LiveState::Failed;
        live.error = Some(error);
        live.fields = None;
        live.published = false;
        self.settle();
        true
    }

    /// The operator's Reconnect of a disconnected device, made by the plugin that serves it. Unlike Close
    /// and Apply, only this device is touched, its row, windows and Remote stay, and what this program had
    /// set on it since its Init is put back (PLUGIN_PROTOCOL §7). Refused while a run still holds it.
    pub(crate) fn reconnect_device(&mut self, id: &str, request: u64) -> Result<(), String> {
        let live = self.devices.get(id).filter(|live| live.state == LiveState::Open && !live.close_pending).ok_or_else(|| format!("{id} is not open"))?;
        if !live.lost { return Err(format!("{} is not disconnected", live.entry.role)); }
        if live.reconnecting { return Err(format!("{} is reconnecting", live.entry.role)); }
        let users = self.device_use(id).users();
        if !users.is_empty() { return Err(format!("{}: not reconnected -- {}", self.device_role(id), in_use(&users))); }
        let ticket = self.ticket(Ticket::Reconnect { device: id.to_owned(), request });
        let live = self.devices.get_mut(id).unwrap();
        live.reconnecting = true;
        live.serial_faults.clear();
        self.plugins.call(id, ticket, "reconnect", &json!({}));
        Ok(())
    }

    /// Reconnect is over; how the device stands since came as its event.
    pub(crate) fn reconnect_answered(&mut self, id: &str, request: u64, result: Result<Value, String>) {
        if let Some(live) = self.devices.get_mut(id) { live.reconnecting = false; }
        let role = self.device_role(id).to_owned();
        self.replies.push((request, result.map(|_| json!({"device": id})).map_err(|error| format!("{role} did not reconnect: {error}"))));
    }

    /// Its instrument stopped answering during `call` (`error`), or did not open again at a Reconnect: its
    /// row says so until one does. False for a row that is not open (closing, or gone meanwhile).
    pub(crate) fn device_disconnected(&mut self, id: &str, call: &str, error: &str) -> bool {
        let Some(live) = self.devices.get_mut(id).filter(|live| live.state == LiveState::Open) else { return false };
        (live.lost, live.error) = (true, Some(error.to_owned()));
        say_device("device_disconnected", &live.entry, json!({"call": call, "error": error}));
        let tried = call == "reconnect";
        self.report = (format!("{} {}: {error}", live.entry.role, if tried { "did not reconnect" } else { "disconnected" }), "error");
        self.log_device(id, &if tried { format!("did not reconnect: {error}") } else { format!("disconnected at {call}: {error}") });
        true
    }

    /// It is connected again, `changed` the settings that are not what they were. False for a row that is not open.
    pub(crate) fn device_reconnected(&mut self, id: &str, changed: &[String]) -> bool {
        let Some(live) = self.devices.get_mut(id).filter(|live| live.state == LiveState::Open) else { return false };
        (live.lost, live.error) = (false, None);
        say_device("device_reconnected", &live.entry, if changed.is_empty() { json!({}) } else { json!({"changed": changed}) });
        let said = if changed.is_empty() { "connected again".to_owned() } else { format!("connected again, with other settings: {}", changed.join("; ")) };
        self.report = (format!("{} {said}", live.entry.role), if changed.is_empty() { "task" } else { "warning" });
        self.log_device(id, &said);
        true
    }

    pub(crate) fn device_closed(&mut self, id: &str, error: Option<String>) -> bool {
        if let Some(live) = self.devices.get_mut(id) {
            say_device("device_closed", &live.entry, json!({"ms": ms_since(live.asked.take()), "outcome": if error.is_some() { "failed" } else { "closed" },
                "error": error}));
        }
        if let Some(error) = error {
            if !self.devices.contains_key(id) { return false; }
            self.log_device(id, &format!("close failed: {error}"));
            let Some(live) = self.devices.get_mut(id) else { return false };
            live.state = LiveState::Failed;
            live.close_failed = true;
            live.error = Some(format!("Close failed; device may still be held: {error}"));
            live.close_pending = false;
            self.settle();
            return true;
        }
        let Some(live) = self.devices.remove(id) else { return false };
        if let Some(entry) = live.reopen { self.open_entry(entry); }
        self.settle();
        true
    }

    /// Device Control open/Refresh, or a unit chosen for some fields (`units`:
    /// field -> spelling, "" = its own unit): the device reads every field,
    /// those in the spelling they are read in. `keep`: the operator picked
    /// those units, and the apparatus keeps them (unsaved until Save) -- the
    /// unit the field is then read, recorded and scanned in; a window's own
    /// default is this session's only.
    pub(crate) fn read_device(&mut self, id: &str, units: Option<&Map<String, Value>>, keep: bool, reread: Reread, request: Option<u64>) -> Result<(), String> {
        self.refuse_published(&[id])?;
        let live = self.devices.get_mut(id).filter(|live| live.state == LiveState::Open).ok_or_else(|| format!("{id} is not open"))?;
        let mut picked: Vec<(String, &str)> = Vec::new();
        for (field, unit) in units.into_iter().flatten() {
            let unit = unit.as_str().ok_or("A unit is a spelling such as MHz")?.trim();
            if unit.is_empty() { live.units.remove(field); } else { live.units.insert(field.clone(), unit.to_owned()); }
            picked.push((field.clone(), unit));
        }
        if keep {
            let row = self.apparatus.draft.iter_mut().find(|entry| entry.instance_id == id);
            for entry in row.into_iter().map(|entry| &mut entry.units).chain([&mut live.entry.units]) {
                for (field, unit) in &picked {
                    if unit.is_empty() { entry.remove(field); } else { entry.insert(field.clone(), (*unit).to_owned()); }
                }
            }
        }
        let mut call = json!({"units": live.units});
        match reread {
            Reread::Whole => {}
            Reread::Unasked => call["unasked"] = json!(true),
            Reread::No => call["reread"] = json!(false),
        }
        let ticket = self.ticket(Ticket::Fields { device: id.to_owned(), request });
        self.devices.get_mut(id).unwrap().fields_ticket = Some(ticket);
        self.plugins.call(id, ticket, "fields", &call);
        Ok(())
    }

    /// Stop all, asked as `request`, has driven the outputs safe but for `failures`: a device whose fields were read is read
    /// again, so that Device Control shows what is off now.
    pub fn made_safe(&mut self, request: u64, failures: &[String], host: &dyn Host) {
        self.replies.push((request, if failures.is_empty() { Ok(json!({"outputs": "safe"})) } else { Err(format!("Not every output reported safe: {}", failures.join("; "))) }));
        self.tell_outcomes(std::time::Instant::now(), host);
        let shown: Vec<String> = self.devices.iter().filter(|(_, live)| live.state == LiveState::Open && !live.lost && live.fields.is_some()
            && self.live_type(live).is_some_and(|item| !item.physical_outputs.is_empty())).map(|(id, _)| id.clone()).collect();
        for id in shown { let _ = self.read_device(&id, None, false, Reread::Unasked, None); }
    }

    /// What the device read back of a tune of `field`, in the `unit` it was given in (None: the field's own),
    /// stands in its row at once where the row is read in that unit; the reading after it brings the rest.
    pub(crate) fn show_readback(&mut self, id: &str, field: &str, unit: Option<&str>, readback: &Value) {
        let Some(live) = self.devices.get_mut(id) else { return };
        let own = !live.units.contains_key(field);
        let row = live.fields.as_mut().and_then(Value::as_array_mut).and_then(|rows| rows.iter_mut().find(|row| row["field"]["name"] == field));
        if let Some(row) = row.filter(|row| unit.map_or(own, |unit| row["field"]["unit"] == unit)) { row["current"] = readback.clone(); }
    }

    /// Device Control Apply of one field, under the claims on that device.
    pub(crate) fn tune_device(&mut self, params: &Value, request: u64) -> Result<(), String> {
        let id = text(params, "device")?;
        let field = text(params, "field")?;
        let live = self.devices.get(id).filter(|live| live.state == LiveState::Open).ok_or_else(|| format!("{id} is not open"))?;
        let row = live.fields.as_ref().and_then(|fields| fields.as_array())
            .and_then(|fields| fields.iter().find(|item| item["field"]["name"] == field));
        if row.is_some_and(|item| item["field"]["derived"] == true) { return Err(format!("{field}: {READ_FROM_DEVICE}")); }
        let live_write = row.is_some_and(|item| item["live_write"] == true);
        let policy = self.tune_policy(id, field, live_write, live.risk.as_deref());
        // Whether a held device's field is live-safe, and what it is coupled to, the device says with its fields: asked
        // for them where nobody has read them, and the tune is judged by the answer (`fields_to_tune`).
        if row.is_none() && policy.as_ref().is_err_and(|reason| reason == NOT_LIVE) {
            if live.fields.is_some() { return Err(format!("{id} has no field {field:?}")); }
            let call = json!({"units": live.units, "reread": false});
            let ticket = self.ticket(Ticket::FieldsToTune { device: id.to_owned(), tune: params.clone(), request });
            self.plugins.call(id, ticket, "fields", &call);
            return Ok(());
        }
        policy.map_err(|reason| format!("{field}: {reason}"))?;
        let unit = params["unit"].as_str().filter(|unit| !unit.is_empty());
        let ticket = self.ticket(Ticket::Tune { device: id.to_owned(), field: field.to_owned(), unit: unit.map(str::to_owned), request });
        let mut call = json!({"field": field, "value": params["value"]});
        if let Some(unit) = unit { call["unit"] = json!(unit); }
        self.plugins.call(id, ticket, "tune", &call);
        Ok(())
    }

    /// The fields a tune waited for (`tune_device`) are read: it is judged by them now, or by a reading its row has had since.
    pub(crate) fn fields_to_tune(&mut self, id: &str, tune: &Value, request: u64, read: Result<Value, String>) {
        let judged = read.and_then(|fields| {
            if let Some(live) = self.devices.get_mut(id).filter(|live| live.state == LiveState::Open) { live.fields.get_or_insert(fields); }
            self.tune_device(tune, request)
        });
        if let Err(error) = judged { self.replies.push((request, Err(error))); }
    }

    /// v2's Device Control field policy: may `field` of `id` be tuned now (else why not).
    fn tune_policy(&self, id: &str, field: &str, live_write: bool, risk: Option<&str>) -> Result<(), String> {
        if self.devices.get(id).is_some_and(|live| live.published) { return Err(PUBLISHED.into()); }
        if self.device_lost(id).is_some() { return Err("The device is disconnected".into()); }
        let using = self.device_use(id);
        if let Some(user) = using.outside { return Err(in_use(&[user])); }
        let claims = using.runs;
        // v2 field_policy: a claim protects its fields and every field coupled to them through the
        // device's dependency groups.
        let coupled = self.coupled_fields(id, field);
        let protected: Vec<&str> = claims.iter().filter(|claim| claim.protected.as_ref().is_none_or(|fields| fields.iter().any(|name| coupled.contains(name))))
            .map(|claim| claim.node_name.as_str()).collect();
        if !protected.is_empty() { return Err(format!("Protected by {}", protected.join(", "))); }
        if claims.is_empty() { return Ok(()); }
        if !live_write { return Err(NOT_LIVE.into()); }
        if !risk_covers(claims.iter().map(|claim| claim.run.as_str()), risk) { return Err("Accept risk to edit this unclaimed live-safe field".into()); }
        Ok(())
    }

    /// `field` and every field its device couples it to, through dependency groups that share a field.
    fn coupled_fields(&self, id: &str, field: &str) -> BTreeSet<String> {
        let groups: Vec<Vec<String>> = self.devices.get(id).and_then(|live| live.fields.as_ref()).and_then(Value::as_array).into_iter().flatten()
            .map(|row| row["dependency_group"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_owned).collect()).collect();
        let mut reached = BTreeSet::from([field.to_owned()]);
        loop {
            let more: Vec<&String> = groups.iter().filter(|group| group.iter().any(|name| reached.contains(name))).flatten()
                .filter(|name| !reached.contains(*name)).collect();
            if more.is_empty() { return reached; }
            reached.extend(more.into_iter().cloned());
        }
    }

    /// Device Control rows (WORKBENCH_COMMANDS §3.3 `TunableField`): each tunable field the
    /// plugin read (`{field, current, live_write, device_limits, dependency_group}`): what it reads,
    /// in which unit, and whether it can be tuned now (else why not); as a Control, its form.
    /// Its readback and the device's own range are written there as v2 wrote them
    /// (`current_text`, `limits_text`: format_quantity in the row's spelling, an
    /// inexact conversion rounded after "≈ "; `current_exact`, `limits_exact`: every digit), a
    /// number with more than one spelling offers them (`units`, re-read by
    /// `read_device {units}`), and `status` is v2's word for the row at rest.
    pub(crate) fn tunable_rows(&self, id: &str, live: &Live, read: &Value) -> Value {
        let mut owners: Vec<String> = self.claims_on(id).into_iter().map(|claim| claim.node_name).collect();
        owners.dedup();
        Value::Array(read.as_array().into_iter().flatten().filter_map(|item| {
            let field: fields::Field = serde_json::from_value(item["field"].clone()).ok()?;
            let live_write = item["live_write"] == true;
            let current = &item["current"];
            let values: Map<String, Value> = [(field.name.clone(), current.clone())].into_iter().collect();
            let mut form = fields::controls(std::slice::from_ref(&field), &values, "tunable", &[]).pop()?;
            // A derived field is a reading (a stage's state): shown, never tuned.
            let policy = if field.derived { Err(READ_FROM_DEVICE.to_owned()) } else { self.tune_policy(id, &field.name, live_write, live.risk.as_deref()) };
            // Editable while a run holds the device: only the accepted risk lets it be, and the row says so where
            // it said what to accept (the row keeps its height as the switch turns).
            let note = if policy.is_ok() && !owners.is_empty() { format!("Editable at your risk while {} runs", owners.join(", ")) } else { String::new() };
            let unit = field.unit.as_deref().unwrap_or("");
            let picked = live.units.contains_key(&field.name);
            let (current_text, current_exact) = reading_text(current, unit, picked, field.step);
            let (limits_text, limits_exact) = item["device_limits"].as_array().filter(|pair| pair.len() == 2)
                .map(|pair| [&pair[0], &pair[1]].map(|bound| reading_text(bound, unit, picked, field.step)))
                .map(|[low, high]| (format!("{} to {}", low.0, high.0), format!("{} to {}", low.1, high.1))).unwrap_or_default();
            let outside = current.as_f64().is_some_and(|value| field.minimum.is_some_and(|low| value < low) || field.maximum.is_some_and(|high| value > high));
            let (status, severity) = if self.device_lost(id).is_some() { ("Disconnected", "warning") } else if field.derived { ("Read only", "idle") }
                else if policy.is_err() { ("Protected", "warning") } else if outside { ("Stands outside its bounds", "warning") } else { ("Ready", "idle") };
            let numeric = matches!(field.kind.as_str(), "float" | "int") && field.choices.is_empty();
            let mut row = json!({"name": field.name, "label": form["label"], "current": current, "unit": unit,
                "editable": policy.is_ok(), "reason": policy.err().unwrap_or_default()});
            for (key, value) in [("desired", current.clone()), ("live_write", json!(live_write)),
                ("device_limits", item["device_limits"].clone()), ("dependency_group", item["dependency_group"].clone()),
                ("current_text", json!(current_text)), ("current_exact", json!(current_exact)),
                ("limits_text", json!(limits_text)), ("limits_exact", json!(limits_exact)),
                ("units", json!(if numeric { unit_choices(unit) } else { Vec::new() })),
                // Read in the unit the apparatus keeps for it: a window's default does not replace it.
                ("unit_kept", json!(live.entry.units.contains_key(&field.name))),
                ("status", json!(status)), ("severity", json!(severity)), ("note", json!(note))] { form[key] = value; }
            // Said once, by the row itself.
            if let Some(form) = form.as_object_mut() { form.retain(|key, _| row.get(key).is_none()); }
            row[crate::FORM] = form;
            Some(row)
        }).collect())
    }

    /// Whether accepting risk would open anything: a claimed device with a field
    /// no claim protects that can be written live (v2 `risk_possible`).
    fn risk_possible(&self, id: &str, live: &Live) -> bool {
        let claims = self.claims_on(id);
        !claims.is_empty() && live.fields.as_ref().and_then(Value::as_array).is_some_and(|rows| rows.iter().any(|item| {
            let name = item["field"]["name"].as_str().unwrap_or("");
            item["live_write"] == true && !claims.iter().any(|claim| claim.protected.as_ref().is_none_or(|fields| fields.iter().any(|field| field == name)))
        }))
    }

    /// Device Control's title and policy line (v2 projection `owner_names`, `reason`, `risk_enabled`).
    fn control_policy(&self, id: &str, live: &Live) -> Value {
        let mut owners: Vec<String> = self.claims_on(id).into_iter().map(|claim| claim.node_name).collect();
        owners.dedup();
        // Disconnected, the page still shows what was read before, and says that nothing answers now.
        let reason = if self.device_lost(id).is_some() { "Disconnected: Reconnect it in the Device Manager" }
            else if owners.is_empty() { "No active Logic uses this device" }
            else { "Risk acceptance applies only to unclaimed live-safe fields" };
        json!({"owners": owners, "risk_enabled": self.risk_possible(id, live), "reason": reason})
    }

    pub(crate) fn accept_device_risk(&mut self, id: &str, accepted: bool) -> Result<Value, String> {
        let run = self.claims_on(id).first().map(|claim| claim.run.clone());
        let live = self.devices.get(id).ok_or_else(|| format!("{id} is not open"))?;
        if accepted && run.is_some() && !self.risk_possible(id, live) {
            return Err("Every live-writable field of this device is protected by the run that holds it; there is no risk to accept".into());
        }
        let live = self.devices.get_mut(id).ok_or_else(|| format!("{id} is not open"))?;
        live.risk = if accepted { Some(run.ok_or("No run holds this device; there is no risk to accept")?) } else { None };
        Ok(json!({"device": id, "accepted": live.risk.is_some()}))
    }

    /// The commands an open device declares (PLUGIN_PROTOCOL §8).
    fn commands_of(&self, id: &str) -> Result<&[Value], String> {
        let live = self.devices.get(id).filter(|live| live.state == LiveState::Open).ok_or_else(|| format!("{id} is not open"))?;
        Ok(self.live_type(live).map_or(&[], |item| &item.commands))
    }

    /// Whether a device is open and declares the command.
    pub fn device_has(&self, id: &str, command: &str) -> bool {
        self.commands_of(id).is_ok_and(|commands| commands.iter().any(|declared| declared["name"] == command))
    }

    /// Run one of an open device's own commands in its instance; the reply follows its answer. `reads`: only one that
    /// changes nothing, and with none named which there are.
    pub(crate) fn device_command(&mut self, params: &Value, reads: bool, request: u64) -> Result<Option<Value>, String> {
        let instance = text(params, "device")?;
        let commands = self.commands_of(instance)?;
        let Some(name) = params["command"].as_str() else { return Ok(Some(json!({"device": instance, "commands": command_rows(commands)}))) };
        let declared = commands.iter().find(|declared| declared["name"] == name).cloned().ok_or_else(|| {
            let has: Vec<&str> = commands.iter().filter_map(|declared| declared["name"].as_str()).collect();
            if has.is_empty() { format!("{instance} has no commands of its own") } else { format!("{instance} has no command {name:?}; it has {}", has.join(", ")) }
        })?;
        if reads && declared["read_only"] != true { return Err(format!("{name} does not only read; device_command runs it")); }
        self.refuse_published(&[instance])?;
        // A command that drives the device waits for no one: a run or an outside driver using it refuses it (v2 DeviceUseBusy).
        if declared["drives"] == true {
            let users = self.device_use(instance).users();
            if !users.is_empty() { return Err(in_use(&users)); }
        }
        let fields: Vec<fields::Field> = serde_json::from_value(declared["params"].clone()).unwrap_or_default();
        let supplied = params["arguments"].as_object().cloned().unwrap_or_default();
        let (mut values, _) = fields::project_values(&fields, &supplied, true).map_err(|error| format!("{name}: {error}"))?;
        // The file a command names (its declared `file`) is the workspace's when relative (v2
        // lab_editor_action's workspace_path); the plugin host reads or writes it on this computer.
        if let Some(param) = declared["file"]["param"].as_str() {
            if let Some(path) = values.get(param).and_then(Value::as_str).filter(|path| !path.trim().is_empty()) {
                let resolved = self.workspace.resolve(path.trim()).display().to_string();
                values.insert(param.into(), json!(resolved));
            }
        }
        let ticket = self.ticket(Ticket::Command { request });
        self.plugins.call(instance, ticket, "command", &json!({"name": name, "params": values}));
        Ok(None)
    }

    pub(crate) fn apparatus_state(&self) -> Value {
        let pending = self.apparatus.draft.iter().any(|entry| self.devices.get(&entry.instance_id).is_none_or(|live| live.entry != *entry))
            || self.devices.keys().any(|id| self.apparatus.draft.iter().all(|entry| &entry.instance_id != id))
            // v2 _active_differs: a device that failed (a type this machine builds) is not loaded,
            // and changed simulation settings are a changed apparatus: Apply opens them.
            || self.devices.values().any(|live| live.state == LiveState::Failed && self.catalog.get(&live.entry.type_id).is_some())
            || self.applied_simulation.as_ref().is_some_and(|applied| *applied != self.apparatus.simulation);
        let action = if self.devices.is_empty() { (!self.apparatus.draft.is_empty()).then_some("init") }
            else if pending { Some("apply") } else { Some("shut_down") };
        let busy = self.devices.values().filter(|live| matches!(live.state, LiveState::Opening | LiveState::Closing)).count();
        // The row being found says what it is finding ("finding sequencer's UART port").
        let finding = self.resolution.as_ref().and_then(|(_, row)| self.devices.get(row.as_deref()?)).filter(|live| live.resolving)
            .map(|live| format!(" · finding {}'s {}", live.entry.role, self.blank_field(&self.sought(live)).unwrap_or_else(|| "settings".into()))).unwrap_or_default();
        json!({
            "path": self.apparatus.path, "dirty": self.apparatus.dirty(), "unread": self.apparatus.unread,
            "simulation": self.apparatus.simulation,
            "unavailable": self.catalog.errors.iter().map(|(module, reason)| json!({"module": module, "reason": reason})).collect::<Vec<_>>(),
            "templates": self.catalog.templates.iter().map(|(name, _)| name.clone()).collect::<Vec<_>>(),
            "discovered": self.apparatus.discovered.iter().map(Find::tree).collect::<Vec<_>>(),
            "action": action,
            "report": {"text": self.report.0, "severity": self.report.1},
            // The device types are still being found: what needs them (Add, a template, Scan, Init) waits,
            // the file (Open, Save) does not.
            "discovering": self.plugins.discovering(),
            // v2's busy words: the scan, else the device change under way.
            "busy": if self.scan.is_some() { Some("scanning hardware".to_owned()) }
                    else if let Some(restarting) = &self.restarting { Some(format!("restarting {}'s USB device", restarting.port)) }
                    else { self.settling.as_ref().map(|state| match state {
                        Settling::Init => "initializing devices".to_owned(),
                        Settling::Apply => "applying device changes".to_owned(),
                        Settling::Close(id) => format!("closing {}", self.device_role(id)),
                        Settling::Shutdown => "shutting down devices".to_owned(),
                        Settling::Restart { device, .. } => format!("opening {} again", self.device_role(device)),
                        Settling::Reopen(ids) => format!("opening {} again", ids.iter().map(|id| self.device_role(id)).collect::<Vec<_>>().join(", ")),
                    }).or_else(|| (busy > 0).then(|| "applying device changes".to_owned())).map(|words| words + &finding) },
        })
    }

    /// Device types for the Device Manager's Add and each row's Type.
    pub(crate) fn device_types(&self) -> Vec<Value> { self.catalog.devices().map(crate::TypeDescriptor::summary).collect() }

    /// Whether there is such a device: one of the apparatus, or one taken out of it that is still open.
    pub fn has_device(&self, id: &str) -> bool { self.devices.contains_key(id) || self.apparatus.draft.iter().any(|entry| entry.instance_id == id) }

    pub(crate) fn device_rows(&self) -> Vec<Value> {
        let mut ids: Vec<&str> = self.apparatus.draft.iter().map(|entry| entry.instance_id.as_str()).collect();
        ids.extend(self.devices.keys().map(String::as_str).filter(|id| !self.apparatus.draft.iter().any(|entry| entry.instance_id == *id)));
        ids.into_iter().map(|id| {
            let draft = self.apparatus.draft.iter().find(|entry| entry.instance_id == id);
            let live = self.devices.get(id);
            let entry = draft.or(live.map(|live| &live.entry)).unwrap();
            let descriptor = self.catalog.get(&entry.type_id);
            let state = match live.map(|live| live.state) {
                None => "draft", Some(LiveState::Opening) => "opening",
                Some(LiveState::Open) if live.is_some_and(|live| live.lost) => "disconnected",
                Some(LiveState::Open) => "open",
                Some(LiveState::Closing) => "closing", Some(LiveState::Failed) => "failed",
            };
            let pending = match (draft, live) {
                (Some(_), None) => Some("add"),
                (None, Some(_)) => Some("remove"),
                (Some(draft), Some(live)) if draft.type_id != live.entry.type_id || draft.parameters != live.entry.parameters => Some("change"),
                _ => None,
            };
            let claims: Vec<Value> = self.claims_on(id).into_iter().map(|claim| json!({"node_id": claim.node, "run": claim.run,
                "protected_fields": claim.protected, "exclusive": claim.exclusive})).collect();
            // What it is once open (a remote row: the publisher's type); its settings stay its row's.
            let kind = live.and_then(|live| live.descriptor.as_ref()).or(descriptor);
            json!({
                "instance_id": id, "role": entry.role, "type_id": entry.type_id,
                "family": kind.map(|item| item.family.as_str()).unwrap_or("Unavailable"),
                "label": kind.map(crate::TypeDescriptor::label).unwrap_or(&entry.type_id),
                "parameters": entry.parameters,
                "state": state, "pending": pending, "error": live.and_then(|live| live.error.clone()),
                // Opening, its blank settings being found first (Init's resolve phase).
                "resolving": live.is_some_and(|live| live.resolving),
                "close_failed": live.is_some_and(|live| live.close_failed),
                // The operator's Reconnect of a disconnected one is under way.
                "reconnecting": live.is_some_and(|live| live.reconnecting),
                // Serial ports its open or search found refused by their driver: each offers its USB device's restart.
                "refused_ports": self.refused_ports(id),
                // What the open device says of itself: its maker, model, serial number, firmware.
                "device_info": live.map(|live| live.working_point["device_info"].clone()).unwrap_or(Value::Null),
                "claimed_by": claims,
                "physical_outputs": kind.map(|item| item.physical_outputs.iter().map(|output| json!({"name": output.name})).collect::<Vec<_>>()).unwrap_or_default(),
                // What it can be told beside its fields; `device_query` says what each does and takes.
                "commands": kind.filter(|_| matches!(state, "open" | "disconnected")).map(|item| item.commands.iter().map(|command| command["name"].clone()).collect::<Vec<_>>()).unwrap_or_default(),
                "fields": live.and_then(|live| live.fields.as_ref().map(|read| self.tunable_rows(id, live, read))),
                // Accepted for the run that holds the device now: a risk taken for a run that has ended covers nothing.
                "risk_accepted": live.is_some_and(|live| risk_covers(self.claims_on(id).iter().map(|claim| claim.run.as_str()), live.risk.as_deref())),
                // Remote on (v2's switch); `remote`: where a device another computer publishes is.
                "published": live.is_some_and(|live| live.published),
                "publishable": live.is_some_and(|live| live.state == LiveState::Open && live.descriptor.is_none() && !live.lost),
                "remote": live.map(|live| live.working_point["remote"].clone()).unwrap_or(Value::Null),
                // Who holds the board of this computer's own pulse server while another of its clients does (its `held_by` fact).
                "held_by": live.map(|live| live.working_point["facts"]["held_by"].clone()).unwrap_or(Value::Null),
                // Its settings page, and Device Control's window and policy line.
                crate::FORM: {
                    "controls": descriptor.map(|item| fields::controls(&item.parameters, &entry.parameters, "device", &[])).unwrap_or_default(),
                    "control_window": kind.map(|item| item.control_window.as_str()).unwrap_or(""),
                    "policy": live.filter(|live| live.fields.is_some()).map(|live| self.control_policy(id, live)),
                },
            })
        }).collect()
    }

    /// Why an open device's instrument is not there (`Live::lost`), when it is not.
    pub(crate) fn device_lost(&self, id: &str) -> Option<&str> {
        self.devices.get(id).filter(|live| live.state == LiveState::Open && live.lost).map(|live| live.error.as_deref().unwrap_or("it does not answer"))
    }

    /// Open instances providing `capability`, in operator order: (instance_id, role).
    pub(crate) fn device_options(&self, capability: &str) -> Vec<(String, String)> {
        let mut options: Vec<(String, String)> = self.apparatus.draft.iter().map(|entry| entry.instance_id.clone())
            .chain(self.devices.keys().cloned()).collect::<Vec<_>>().into_iter()
            .filter_map(|id| self.devices.get(&id).filter(|live| live.state == LiveState::Open)
                .filter(|live| self.live_type(live).is_some_and(|item| item.capabilities.iter().any(|token| token == capability)))
                .map(|live| (id.clone(), live.entry.role.clone())))
            .collect();
        let mut seen = BTreeSet::new();
        options.retain(|(id, _)| seen.insert(id.clone()));
        options
    }

    pub(crate) fn capability_of(&self, id: &str, capability: &str) -> bool {
        self.devices.get(id).and_then(|live| self.live_type(live))
            .is_some_and(|item| item.capabilities.iter().any(|token| token == capability))
    }

    /// Published on the bench fabric (no run here may claim it).
    pub(crate) fn device_published(&self, id: &str) -> bool { self.devices.get(id).is_some_and(|live| live.published) }

    pub(crate) fn device_open(&self, id: &str) -> bool { self.devices.get(id).is_some_and(|live| live.state == LiveState::Open && !live.close_pending) }
    pub(crate) fn device_role<'a>(&'a self, id: &'a str) -> &'a str {
        self.devices.get(id).map(|live| live.entry.role.as_str())
            .or_else(|| self.apparatus.draft.iter().find(|entry| entry.instance_id == id).map(|entry| entry.role.as_str())).unwrap_or(id)
    }
}

/// Whether the risk the operator accepted (`risk`: the run it was accepted for) covers the runs that hold a
/// device now: there are some, and each is that run. A risk accepted for a run that has ended covers nothing.
/// The one rule for both what may be tuned and what Device Control's switch shows.
fn risk_covers<'a>(mut runs: impl Iterator<Item = &'a str>, risk: Option<&str>) -> bool {
    let Some(risk) = risk else { return false };
    let mut any = false;
    runs.all(|run| { any = true; run == risk }) && any
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_risk_covers_only_the_run_it_was_accepted_for() {
        assert!(risk_covers(["run-2"].into_iter(), Some("run-2")));
        // Accepted for a run that has ended, the next run holding the device is not covered: the switch reads off.
        assert!(!risk_covers(["run-2"].into_iter(), Some("run-1")));
        assert!(!risk_covers(std::iter::empty(), Some("run-1")));
        assert!(!risk_covers(["run-2"].into_iter(), None));
        assert!(!risk_covers(["run-2", "run-3"].into_iter(), Some("run-2")));
    }

    #[test]
    fn readings_read_as_v2_wrote_them_and_spellings_group_by_family() {
        let shown = |value: Value, unit: &str, picked: bool| reading_text(&value, unit, picked, None).0;
        assert_eq!(shown(json!(120000000.0), "Hz", false), "120 MHz");
        assert_eq!(shown(json!(120000000.0), "Hz", true), "120000000 Hz");
        assert_eq!(shown(json!(0.0001), "s", false), "100 µs");
        assert_eq!(shown(json!(-3.02), "dBm", false), "-3.02 dBm");
        assert_eq!(shown(json!(7), "", false), "7");
        assert_eq!(shown(json!("idle"), "Hz", false), "idle");
        assert_eq!(shown(Value::Null, "Hz", false), "\u{2014}");
        // 40 mVpp read in dBm: rounded and said to be, every digit kept for the tooltip; float dust cleaned.
        assert_eq!(reading_text(&json!(-23.97940008672037), "dBm", true, None), ("\u{2248} -23.98 dBm".into(), "-23.97940008672037 dBm".into()));
        assert_eq!(reading_text(&json!(-23.97940008672037), "dBm", true, Some(0.1)).0, "\u{2248} -24 dBm");
        assert_eq!(reading_text(&json!(0.30000000000000004), "V", false, None), ("300 mV".into(), "300.00000000000004 mV".into()));
        let hertz: Vec<String> = unit_choices("Hz").iter().map(|choice| choice["value"].as_str().unwrap().to_owned()).collect();
        assert_eq!(hertz, ["GHz", "MHz", "kHz", "Hz"]);
        // Each spelling's decade against the row's unit, where a decimal shift reaches it.
        let decades = |unit: &str| unit_choices(unit).iter().map(|choice| (choice["value"].as_str().unwrap().to_owned(), choice["decade"].clone())).collect::<Vec<_>>();
        assert_eq!(decades("MHz")[0], ("GHz".to_owned(), json!(3)));
        assert_eq!(decades("MHz")[3], ("Hz".to_owned(), json!(-6)));
        let power = decades("mVpp");
        assert!(power.contains(&("Vpp".to_owned(), json!(3))) && power.contains(&("dBm".to_owned(), Value::Null)) && power.contains(&("mW".to_owned(), Value::Null)));
        let power = DEFAULT_UNITS.choice_tree("dBm");
        assert_eq!(power[0], ("dBm".to_owned(), vec!["dBm".to_owned()]));
        assert!(power.iter().any(|(trunk, leaves)| trunk == "W" && leaves.contains(&"mW".to_owned())));
        assert!(unit_choices("1").is_empty() && unit_choices("count").is_empty());
    }
}
