//! One Figure document served to one page by a program without the desktop's windows and
//! workbench (the Atom Workbench): the Runtime its data is committed to, its panels' bindings
//! and the document that draws them, driven by the page's JSON commands one at a time. The
//! page's board is the desktop's (`views/board.ts`), so the commands and the state are the
//! desktop's; what this adds is the page's way to commit data (`run`) and to place a panel
//! (`add_panel`), which on the desktop the acquisition and the workbench do.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde_json::{json, Map, Value};
use zlc_core::dataset::{DataBlock, Validity};
use zlc_core::runtime::{Bundle, Declaration, Generation, Input, ReadKind, Runtime, Storage};
use zlc_core::scan::{AxisSpec, Plan, PlanSpec};
use zlc_core::schema::{Axis, Coordinates, DatasetSchema, Domain, DomainRole, ValidityContract, ValueSchema};
use zlc_core::{DType, OwnedBuffer};
use crate::configuration::resolve::Defaults;
use crate::document::{error_text, Effect, FigureDocument};
use crate::fit::FitEngine;
use crate::interaction::gesture::InteractionDefaults;
use crate::render::panel::NativeRendererFactory;
use crate::session::{EngineFitLayer, SessionServices};

use crate::host::panels::{authored, spell_numbers, takes_overlay, Panels};
use crate::session::RgbaFront as Front;
use crate::host::read::HostRead;

/// The commands the document answers itself, given the panels' targets and reads.
/// `save` is the document's Save figure (`document/effects.rs`): the panel as shown, its picture and its archive -- the data, the
/// recipe and the read's provenance -- which the desktop's Figure Viewer opens (`figure::read_document`).
const DOCUMENT_ACTIONS: [&str; 11] = ["ready", "sync_panels", "configure", "pointer", "scope_step", "focus", "reset_view", "fit", "describe", "get_fit", "save"];

/// The page's words about the pixels it was sent (`Pixels::acknowledge`): the window's, never a command of the document.
pub const PIXEL_ACKNOWLEDGEMENTS: [&str; 3] = ["map_ready", "frame_consumed", "mappings_released"];

/// A picture for a page that is not in the program's window (it is served to a browser): the
/// frame notice a shared view gets (share.rs), carrying its PNG as standard base64.
pub fn served_frame(panel: &str, sequence: u64, front: &Front) -> Result<Value, String> {
    use base64::Engine;
    Ok(json!({"type": "frame", "panel": panel, "sequence": sequence, "width": front.width, "height": front.height,
        "png": base64::engine::general_purpose::STANDARD.encode(crate::host::png(front)?)}))
}

/// What one command left: the message for the page (the accepted state, or the error) and the
/// pictures drawn for it, each with the sequence its state row names.
pub struct Answer { pub message: Value, pub fronts: BTreeMap<String, Front>, pub sequence: u64 }

pub struct Service {
    runtime: Runtime,
    panels: Panels,
    document: FigureDocument<HostRead>,
    /// The state the page was last told: the panels' authored targets live in its rows.
    accepted: Value,
    /// A panel's target from `add_panel`, until the document holds it.
    prepared: BTreeMap<String, Value>,
    /// Each read as the document last saw it, kept while the Runtime gives the same one.
    reads: BTreeMap<(Arc<str>, usize), HostRead>,
    /// The open run of each owner (`run`'s `begin` until its `seal`).
    runs: BTreeMap<String, Generation>,
    sequence: u64,
    /// The program's own queries (`answering`), and the result of the one the command in hand asked.
    query: Option<Query>,
    result: Option<Value>,
}

/// A program's own queries of its page, answered beside the plots (the Atom Workbench's scan plan): given a command
/// neither the page's nor the document's, its result -- the state that answers the command carries it as `result` --
/// or the reason it is refused; None for a command that is not the program's either.
pub type Query = Box<dyn Fn(&Value) -> Option<Result<Value, String>> + Send>;

impl Default for Service { fn default() -> Self { Self::new() } }

fn text<'a>(value: &'a Value, what: &str) -> Result<&'a str, String> { value.as_str().ok_or_else(|| format!("{what} must be text")) }
fn optional(value: &Value, what: &str) -> Result<Option<Arc<str>>, String> {
    if value.is_null() { Ok(None) } else { text(value, what).map(|text| Some(text.into())) }
}
fn list<'a>(value: &'a Value, what: &str) -> Result<&'a Vec<Value>, String> { value.as_array().ok_or_else(|| format!("{what} must be a list")) }

/// An axis as the page states it: `values` (numbers), `labels` (one word per coordinate) or `len`
/// (plain indices); its id, name and role always, its unit where it has one.
fn axis(wire: &Value) -> Result<Arc<Axis>, String> {
    let id = text(&wire["id"], "Axis id")?;
    let (coordinates, labels) = if let Some(values) = wire.get("values") {
        let values = list(values, "Axis values")?.iter().map(|value| value.as_f64().filter(|value| value.is_finite())
            .ok_or_else(|| format!("Axis {id} has a coordinate that is not a finite number"))).collect::<Result<Vec<_>, _>>()?;
        (Coordinates::Numeric(OwnedBuffer::from_vec(values).into()), None)
    } else if let Some(labels) = wire.get("labels") {
        let labels = list(labels, "Axis labels")?.iter().map(|label| text(label, "Axis label").map(Arc::from)).collect::<Result<Vec<Arc<str>>, _>>()?;
        (Coordinates::Index { origin: 0, len: labels.len() }, Some(labels))
    } else {
        let len = wire["len"].as_u64().and_then(|len| usize::try_from(len).ok()).ok_or_else(|| format!("Axis {id} needs values, labels or len"))?;
        (Coordinates::Index { origin: 0, len }, None)
    };
    Axis::new(id.into(), text(&wire["name"], "Axis name")?.into(), text(&wire["role"], "Axis role")?.into(), coordinates,
        optional(&wire["unit"], "Axis unit")?, None, labels, None)
}

/// A dense domain of the listed axes, one dimension each; none: one element.
fn domain(wire: &Value, what: &str) -> Result<Arc<Domain>, String> {
    let axes = list(wire, what)?.iter().map(axis).collect::<Result<Vec<_>, _>>()?;
    if axes.is_empty() { return Domain::new(vec![1], vec![], vec![]); }
    Domain::dense(axes.iter().map(|axis| axis.len()).collect(), axes)
}

/// A scan's geometry as the page states it (`scan`: its `axes`, each `{port, identity, label, unit, values}` and,
/// for an axis that follows another, `coordinate_of` that one's port): the core's plan (`zlc_core::scan`), one play
/// of each point.
pub fn scan_plan(wire: &Value) -> Result<Plan, String> {
    let axes = list(&wire["axes"], "Scan axes")?.iter().map(|axis| Ok(AxisSpec {
        port: text(&axis["port"], "Scan port")?.to_owned(), identity: text(&axis["identity"], "Scan axis identity")?.to_owned(),
        label: text(&axis["label"], "Scan axis label")?.to_owned(), unit: text(&axis["unit"], "Scan axis unit")?.to_owned(),
        values: list(&axis["values"], "Scan axis values")?.iter().map(|value| value.as_f64().ok_or("Scan axis values must be numbers")).collect::<Result<_, _>>()?,
        coordinate_of: optional(axis.get("coordinate_of").unwrap_or(&Value::Null), "Scan axis coordinate_of")?.map(|port| port.to_string()),
        host_advanced: false,
    })).collect::<Result<Vec<_>, String>>()?;
    Plan::new(PlanSpec { axes, scan_repeats: 1, run_repeats: 1 })
}

/// A signal's declaration: its three domains, its value (float64; unit and name where it has
/// them; `validity`: the Cell axes a value can be absent along) and how the Runtime keeps it.
fn declaration(wire: &Value) -> Result<Declaration, String> {
    let signal = text(&wire["signal"], "Signal")?;
    let value = &wire["value"];
    let validity = match value.get("validity") {
        None => ValidityContract::Value,
        Some(axes) => ValidityContract::Components(list(axes, "Validity axes")?.iter().map(|axis| text(axis, "Validity axis").map(Arc::from)).collect::<Result<_, _>>()?),
    };
    let schema = DatasetSchema::new(domain(&wire["repeat"], "Repeat axes")?, domain(&wire["point"], "Point axes")?, domain(&wire["cell"], "Cell axes")?,
        ValueSchema::new(DType::F64, optional(&value["unit"], "Value unit")?, optional(&value["name"], "Value name")?, validity)?)?;
    // A scan's signal: what is declared is one point's Dataset, and the scan's axes are the plan's.
    let schema = match wire.get("scan") { None => schema, Some(scan) => scan_plan(scan)?.dataset_schema(&schema)? };
    let storage = match text(&wire["storage"], "Storage")? {
        "latest" => Storage::Latest, "finite" => Storage::Finite, "snapshot" => Storage::Snapshot,
        other => return Err(format!("Unknown storage {other:?}")),
    };
    Ok(Declaration { signal: signal.into(), schema, storage })
}

/// The block one event carries. A value the event does not have is null: its validity component
/// (the declaration's `validity` axes within one Repeat and Point element) is absent whole.
fn block(schema: &Arc<DatasetSchema>, event: &Value) -> Result<Arc<DataBlock>, String> {
    let numbers = |wire: &Value, what: &str| list(wire, what)?.iter().map(|value| match value {
        Value::Null => Ok(None),
        value => value.as_f64().filter(|value| value.is_finite()).map(Some).ok_or_else(|| format!("{what} must be finite numbers or null")),
    }).collect::<Result<Vec<Option<f64>>, String>>();
    let values = numbers(&event["values"], "Event values")?;
    if values.len() != schema.value_len() { return Err(format!("An event carries {} values; its signal's shape holds {}", values.len(), schema.value_len())); }
    let validity = if values.iter().all(Option::is_some) { Validity::Uniform(true) } else {
        // The mask is Repeat x Point x the validity axes, in Cell order; a value's component is
        // its index with the other Cell axes dropped.
        let cell = schema.domain(DomainRole::Cell);
        let named: Vec<&str> = match schema.value().validity() { ValidityContract::Value => vec![], ValidityContract::Components(axes) => axes.iter().map(|axis| &**axis).collect() };
        let lens: Vec<(usize, bool)> = cell.axes().iter().filter(|axis| axis.coordinate_of().is_none()).map(|axis| (axis.len(), named.contains(&axis.id()))).collect();
        let cells = cell.size();
        let mut present = vec![None; schema.component_mask_len()];
        for (index, value) in values.iter().enumerate() {
            let (outer, mut rest) = (index / cells, index % cells);
            let mut component = 0;
            let mut stride = cells;
            for (len, kept) in &lens {
                stride /= len;
                let at = rest / stride;
                rest %= stride;
                if *kept { component = component * len + at; }
            }
            let kept: usize = lens.iter().filter(|(_, kept)| *kept).map(|(len, _)| len).product();
            let slot = &mut present[outer * kept + component];
            if slot.is_some_and(|present| present != value.is_some()) { return Err("A validity component is present or absent whole".into()); }
            *slot = Some(value.is_some());
        }
        Validity::Mask(OwnedBuffer::from_vec(present.into_iter().map(|present| present.unwrap_or(false)).collect()))
    };
    let sigma = match event.get("sigma") {
        None => None,
        Some(sigma) => Some(OwnedBuffer::from_vec(numbers(sigma, "Event sigma")?.into_iter().map(|sigma| sigma.unwrap_or(f64::NAN)).collect())),
    };
    DataBlock::new(schema.clone(), OwnedBuffer::from_vec(values.into_iter().map(|value| value.unwrap_or(f64::NAN)).collect()).into(), validity, sigma)
}

impl Service {
    pub fn new() -> Self {
        let services = SessionServices { renderers: Arc::new(NativeRendererFactory), fit: Arc::new(EngineFitLayer::new(Arc::new(FitEngine::default()))),
            defaults: Arc::new(Defaults::default()), registry: None, interaction: InteractionDefaults::default() };
        Self { runtime: Runtime::new(), panels: Panels::new(), document: FigureDocument::new(services, Some(Arc::new(crate::figure::ArchiveSaver))), accepted: json!({"panels": []}),
            prepared: BTreeMap::new(), reads: BTreeMap::new(), runs: BTreeMap::new(), sequence: 0, query: None, result: None }
    }

    /// The service answering the program's own queries too.
    pub fn answering(mut self, query: Query) -> Self { self.query = Some(query); self }

    pub fn runtime(&self) -> &Runtime { &self.runtime }

    /// The page's `run`: any of `begin` (the run record and the signals' declarations: an owner's
    /// new run replaces its sealed last one), `commit` (events, each of one declared signal: for a
    /// finite signal one Repeat and Point element at `origin`, else the signal's whole shape; with
    /// `record`, its event record, registered fields only: record_fields.json) and
    /// `seal` (the outcome), in that order. A scan commits once per finished point.
    fn run(&mut self, command: &Value) -> Result<(), String> {
        let owner = text(&command["owner"], "Run owner")?;
        if let Some(begin) = command.get("begin") {
            let outputs = list(&begin["signals"], "Run signals")?.iter().map(declaration).collect::<Result<Vec<_>, _>>()?;
            let generation = self.runtime.begin(owner, outputs, begin["record"].clone()).map_err(|error| error.to_string())?;
            self.runs.insert(owner.to_owned(), generation);
        }
        let generation = self.runs.get(owner).ok_or_else(|| format!("{owner} has no open run"))?.clone();
        if let Some(events) = command.get("commit") {
            let declared = self.runtime.signals();
            let mut inputs = Vec::new();
            // Each event's own record (how it differs: `sample_marks`), under its signal as a producer's output.
            let mut records = serde_json::Map::new();
            for event in list(events, "Run events")? {
                let signal = text(&event["signal"], "Event signal")?;
                if let Some(record) = event.get("record") { records.insert(signal.to_owned(), record.clone()); }
                let source = declared.iter().find(|source| &*source.signal == signal && source.generation.id() == generation.id())
                    .ok_or_else(|| format!("{signal} is not a signal of {owner}'s run"))?;
                let ordinal = event["ordinal"].as_u64().ok_or("Event ordinal must be a whole number")?;
                let (schema, origin) = match event.get("origin") {
                    None => (source.schema.clone(), None),
                    Some(origin) => {
                        let at = |index: usize| origin[index].as_u64().and_then(|at| usize::try_from(at).ok()).ok_or("Event origin is [repeat, point]");
                        let one = Domain::new(vec![1], vec![], vec![])?;
                        (DatasetSchema::new(one.clone(), one, source.schema.domain(DomainRole::Cell).clone(), source.schema.value().clone())?, Some([at(0)?, at(1)?]))
                    }
                };
                inputs.push(Input::Event { signal: signal.into(), ordinal, data: block(&schema, event)?, origin, shot_time: None });
            }
            let metadata = if records.is_empty() { json!({}) } else { json!({"records": records}) };
            zlc_core::record_fields::admit(&format!("plot service run of {owner}"), &metadata)?;
            self.runtime.commit(&generation, &Bundle { inputs, metadata, parents: vec![] }).map_err(|error| error.to_string())?;
        }
        if let Some(outcome) = command.get("seal") {
            self.runtime.seal(&generation, outcome.clone()).map_err(|error| error.to_string())?;
            self.runs.remove(owner);
        }
        Ok(())
    }

    /// The page's own commands, done here; what is left is the document's command.
    fn prepare(&mut self, command: &mut Value) -> Result<(), String> {
        let action = text(&command["action"], "Command action")?.to_owned();
        match action.as_str() {
            "run" => { self.run(command)?; command["action"] = json!("sync_panels"); }
            // A panel is the page's to name: its card, and what the page reads its state by.
            "add_panel" => {
                let panel = text(&command["panel"], "Panel")?.to_owned();
                self.panels.add_as(&self.runtime, &panel, text(&command["signal"], "Panel signal")?, text(&command["kind"], "Plot kind")?)?;
                if command["target"].is_object() { self.prepared.insert(panel, command["target"].clone()); }
                command["action"] = json!("sync_panels");
            }
            "close_panel" => {
                let panel = text(&command["panel"], "Panel")?;
                self.panels.remove(panel);
                self.prepared.remove(panel);
            }
            "configure" => {
                let panel = text(&command["panel"], "Panel")?.to_owned();
                if let Some(patch) = command.get("binding") { self.panels.configure(&self.runtime, &panel, patch)?; }
                if let Some(epoch) = self.panels.epoch(&panel) {
                    if command["parameters"].get("window").is_some() { return Err("Use the panel input Window; it owns both retention and the scientific window".into()); }
                    let previous = self.accepted["panels"].as_array().and_then(|panels| panels.iter().find(|item| item["id"] == panel.as_str()))
                        .and_then(|item| item["data_binding_epoch"].as_u64());
                    if command.get("binding").is_some() || previous != Some(epoch) || command["semantic"].get("kind").is_some() { command["action"] = json!("sync_panels"); }
                }
            }
            // A page that says it is ready holds nothing: no panel, no state, no data of an earlier page.
            "ready" => { let query = self.query.take(); *self = Self::new(); self.query = query; }
            action if DOCUMENT_ACTIONS.contains(&action) => {}
            action => match self.query.as_ref().and_then(|query| query(command)) {
                Some(result) => { self.result = Some(result?); command["action"] = json!("sync_panels"); }
                None => return Err(format!("Unknown command {action:?}")),
            },
        }
        Ok(())
    }

    /// One command of the page, to its end: the state every panel is now in and the pictures
    /// drawn for it. All of it is accepted: there is one page and one command at a time.
    pub fn execute(&mut self, mut command: Value) -> Answer {
        let request = command["id"].clone();
        self.result = None;
        let failed = |error: String| Answer { message: json!({"type": "error", "request": request, "error": error}), fronts: BTreeMap::new(), sequence: 0 };
        if let Err(error) = self.prepare(&mut command) { return failed(error); }
        let sync = command["action"] == "sync_panels";
        let (targets, target_requests) = authored(&self.accepted, self.prepared.iter(), &command);
        command["targets"] = Value::Object(targets);
        command["target_requests"] = Value::Object(target_requests);
        let overlays = BTreeMap::new();
        let mut inputs = Vec::new();
        if sync {
            self.panels.sync_generations(&self.runtime);
            inputs = self.panels.capture(&self.runtime, &command["targets"], &self.accepted, &overlays);
        } else if !matches!(command["action"].as_str(), Some("describe" | "close_panel" | "ready" | "get_fit" | "save")) {
            if let Some(panel) = command["panel"].as_str() {
                inputs = self.panels.capture(&self.runtime, &command["targets"], &self.accepted, &overlays).into_iter().filter(|input| input.panel == panel).collect();
            }
        }
        let mut reads = BTreeMap::new();
        if !inputs.is_empty() || sync {
            let mut used = BTreeSet::new();
            let mut wire = Vec::with_capacity(inputs.len());
            for input in &inputs {
                wire.push(json!({"panel": input.panel, "kind": input.kind, "window": input.window, "signal": input.signal.as_ref(),
                    "epoch": input.epoch, "reason": input.reason, "waiting": input.waiting, "fresh": input.fresh}));
                let Some(source) = &input.read else { continue };
                let key = (input.signal.clone(), match source.kind() { ReadKind::Window(window) => window.width, _ => 0 });
                if !self.reads.get(&key).is_some_and(|cached| cached.read.same_read(source)) {
                    match HostRead::new(source.clone()) { Ok(read) => { self.reads.insert(key.clone(), read); } Err(error) => return failed(error) }
                }
                let mut read = self.reads[&key].clone();
                // No panel here has a chosen overlay: an image kind's own is resolved from its read.
                if !takes_overlay(&input.kind) { read.overlay = Some(None); }
                reads.insert(input.panel.clone(), read);
                used.insert(key);
            }
            if sync { self.reads.retain(|key, _| used.contains(key)); }
            command["inputs"] = json!(wire);
        }
        let execution = match self.document.execute(&command.to_string(), reads, None, None) {
            Ok(execution) => execution,
            Err(error) => { self.document.finish_presentation(&BTreeSet::new(), &BTreeSet::new()); return failed(error_text(&error)); }
        };
        let (mut state, fronts) = (execution.state, execution.fronts);
        // A panel's region that changed with this command, on the signal it was drawn on (null: it went). What it
        // means to the program that produced the signal is that program's (the desktop asks the producer's
        // `selection_patch`; the Atom Workbench narrows its scan plan).
        let selections: Vec<Value> = execution.effects.into_iter().filter_map(|effect| match effect {
            Effect::Selection { panel, source, selection } => Some(json!({"panel": panel, "signal": source.read.key().signal.as_ref(), "selection": selection})),
            _ => None,
        }).collect();
        self.panels.decorate(&mut state, &self.runtime, |_| true);
        let mut shown: BTreeSet<String> = BTreeSet::new();
        self.sequence += 1;
        for panel in state["panels"].as_array_mut().into_iter().flatten() {
            spell_numbers(panel);
            let Some(id) = panel["id"].as_str().map(str::to_owned) else { continue };
            if let Some(front) = fronts.get(&id) {
                panel["frame"] = json!({"width": front.width, "height": front.height, "sequence": self.sequence});
            } else if !panel["display_size"].is_null() {
                // Described by its size alone (a new finite run with nothing yet): no picture, not the last one.
            } else if let Some(old) = self.accepted["panels"].as_array().and_then(|panels| panels.iter().find(|old| old["id"] == id.as_str())) {
                panel["frame"] = old["frame"].clone();
            }
            shown.insert(id);
        }
        self.prepared.retain(|panel, _| !shown.contains(panel));
        let mut decided = shown;
        if command["action"] == "close_panel" { decided.extend(command["panel"].as_str().map(str::to_owned)); }
        self.document.finish_presentation(&decided, &fronts.keys().cloned().collect());
        self.accepted = state.clone();
        let mut message = Map::new();
        message.insert("type".into(), json!("state"));
        message.insert("request".into(), request);
        if let Value::Object(sections) = state { message.extend(sections); }
        if let Some(result) = self.result.take() { message.insert("result".into(), result); }
        if !selections.is_empty() { message.insert("selections".into(), json!(selections)); }
        Answer { message: Value::Object(message), fronts, sequence: self.sequence }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn trace(storage: &str) -> Value {
        json!({"signal": "populations", "storage": storage, "repeat": [],
            "point": [{"id": "time", "name": "t", "role": "sample-time", "unit": "us", "values": [0.0, 1.0, 2.0]}],
            "cell": [{"id": "state", "name": "state", "role": "site", "labels": ["F=1", "F=2"]}],
            "value": {"name": "population", "validity": ["state"]}})
    }

    #[test]
    fn a_committed_run_is_drawn_in_the_panel_the_page_placed() {
        let mut service = Service::new();
        assert_eq!(service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0})).message["type"], "state");
        let placed = service.execute(json!({"id": 2, "action": "add_panel", "panel": "populations", "signal": "populations", "kind": "curve"}));
        assert_eq!(placed.message["panels"][0]["id"], "populations", "{}", placed.message);
        assert!(placed.fronts.is_empty(), "nothing is committed yet");
        let drawn = service.execute(json!({"id": 3, "action": "run", "owner": "atom",
            "begin": {"record": {"scene": "test"}, "signals": [trace("latest")]},
            "commit": [{"signal": "populations", "ordinal": 0, "values": [1.0, 0.0, 0.5, null, 0.25, 0.75], "sigma": [0.1, null, 0.1, null, 0.1, 0.1]}],
            "seal": {"status": "completed"}}));
        assert_eq!(drawn.message["type"], "state", "{}", drawn.message);
        let row = &drawn.message["panels"][0];
        assert!(row["error"].is_null(), "{row}");
        let front = &drawn.fronts["populations"];
        assert_eq!(row["frame"], json!({"width": front.width, "height": front.height, "sequence": drawn.sequence}));
        assert_eq!(row["binding"]["signal"], "populations");
        // The same owner's next run replaces it; the panel follows.
        let again = service.execute(json!({"id": 4, "action": "run", "owner": "atom", "begin": {"record": {}, "signals": [trace("latest")]},
            "commit": [{"signal": "populations", "ordinal": 0, "values": [1.0, 0.0, 0.5, 0.5, 0.25, 0.75]}], "seal": {}}));
        assert!(again.fronts.contains_key("populations"), "{}", again.message);
        let closed = service.execute(json!({"id": 5, "action": "close_panel", "panel": "populations"}));
        assert_eq!(closed.message["panels"], json!([]), "{}", closed.message);
    }

    #[test]
    fn a_finite_run_takes_one_commit_per_point() {
        let mut service = Service::new();
        service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
        service.execute(json!({"id": 2, "action": "add_panel", "panel": "scan", "signal": "populations", "kind": "curve"}));
        let begun = service.execute(json!({"id": 3, "action": "run", "owner": "scan", "begin": {"record": {}, "signals": [trace("finite")]}}));
        assert_eq!(begun.message["type"], "state", "{}", begun.message);
        for point in 0..3 {
            let answer = service.execute(json!({"id": 4 + point, "action": "run", "owner": "scan",
                "commit": [{"signal": "populations", "ordinal": point, "origin": [0, point], "values": [0.5, 0.5]}]}));
            assert_eq!(answer.message["type"], "state", "{}", answer.message);
            assert!(answer.message["panels"][0]["error"].is_null(), "{}", answer.message["panels"][0]);
            assert!(answer.fronts.contains_key("scan"), "point {point} is drawn as it arrives");
        }
        let sealed = service.execute(json!({"id": 9, "action": "run", "owner": "scan", "seal": {}}));
        assert_eq!(sealed.message["signals"][0]["sealed"], true, "{}", sealed.message["signals"]);
    }

    /// The same owner's next finite run is new data: until its first event the panel is described by its size alone --
    /// no picture, not the last run's --, as before the first run's first point; what was authored on it stays. Its
    /// points are drawn as they come, never an empty picture first.
    #[test]
    fn a_new_finite_run_is_shown_empty_until_its_first_event() {
        let mut service = Service::new();
        service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
        service.execute(json!({"id": 2, "action": "add_panel", "panel": "scan", "signal": "populations", "kind": "curve",
            "target": {"semantic": {"kind": "curve"}, "parameters": {}, "size": "2x4"}}));
        let first = service.execute(json!({"id": 3, "action": "run", "owner": "scan", "begin": {"record": {}, "signals": [trace("finite")]}}));
        let row = first.message["panels"][0].clone();
        assert!(first.fronts.is_empty() && row["frame"].is_null() && row["display_size"].is_object(), "{row}");
        for point in 0..3 {
            let answer = service.execute(json!({"id": 4 + point, "action": "run", "owner": "scan",
                "commit": [{"signal": "populations", "ordinal": point, "origin": [0, point], "values": [0.5, 0.5]}]}));
            assert!(answer.fronts.contains_key("scan"), "point {point} is drawn as it arrives");
            assert!(answer.message["panels"][0]["display_size"].is_null(), "{}", answer.message["panels"][0]);
        }
        let drawn = service.execute(json!({"id": 9, "action": "run", "owner": "scan", "seal": {}}));
        let shown = drawn.message["panels"][0]["frame"].clone();
        assert!(shown.is_object(), "{}", drawn.message["panels"][0]);
        assert_eq!((&row["display_size"]["width"], &row["display_size"]["height"]), (&shown["width"], &shown["height"]),
            "the size it is described by is the size it is drawn at");
        let again = service.execute(json!({"id": 10, "action": "run", "owner": "scan", "begin": {"record": {}, "signals": [trace("finite")]}}));
        let fresh = &again.message["panels"][0];
        assert!(again.fronts.is_empty(), "nothing is drawn for a run with no event");
        assert!(fresh["frame"].is_null(), "not the last run's picture: {fresh}");
        assert_eq!(fresh["display_size"], row["display_size"], "its size alone, as before the first run's first point");
        assert_eq!(fresh["target"]["size"], "2x4", "what was authored stays: {fresh}");
        assert!(fresh["error"].is_null(), "{fresh}");
        let point = service.execute(json!({"id": 11, "action": "run", "owner": "scan",
            "commit": [{"signal": "populations", "ordinal": 0, "origin": [0, 0], "values": [0.5, 0.5]}]}));
        let front = point.fronts.get("scan").expect("the new run's first point is drawn");
        assert_eq!((json!(front.width), json!(front.height)), (shown["width"].clone(), shown["height"].clone()), "at the same size");
        assert_eq!(point.message["panels"][0]["target"]["size"], "2x4");
    }

    #[test]
    fn a_scan_signal_has_the_plans_axes_and_takes_a_point_at_its_row() {
        let mut service = Service::new();
        service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
        let scan = json!({"axes": [
            {"port": "a", "identity": "a", "label": "a Δ", "unit": "MHz", "values": [1.0, 2.0, 3.0]},
            {"port": "b", "identity": "b", "label": "b Δ", "unit": "MHz", "values": [5.0, 6.0, 7.0], "coordinate_of": "a"},
            {"port": "c", "identity": "c", "label": "c P", "unit": "mW", "values": [0.1, 0.2]}]});
        assert_eq!(scan_plan(&scan).unwrap().rows(zlc_core::scan::Scope::All, 0, 6).unwrap()[1], vec![1.0, 5.0, 0.2]);
        let signal = json!({"signal": "end", "storage": "finite", "repeat": [], "point": [], "scan": scan,
            "cell": [{"id": "axis", "name": "axis", "role": "site", "labels": ["x", "Total"]}], "value": {"name": "T", "unit": "uK", "validity": ["axis"]}});
        let begun = service.execute(json!({"id": 2, "action": "run", "owner": "scan", "begin": {"record": {}, "signals": [signal]}}));
        assert_eq!(begun.message["type"], "state", "{}", begun.message);
        let schema = service.runtime().signals()[0].schema.clone();
        let point = schema.domain(DomainRole::Point);
        assert_eq!(point.size(), 6);
        assert_eq!(point.axes().iter().map(|axis| axis.id().to_owned()).collect::<Vec<_>>(), ["scan.a", "scan.b", "scan.c"]);
        assert_eq!(point.axes()[1].coordinate_of(), Some("scan.a"));
        service.execute(json!({"id": 3, "action": "add_panel", "panel": "end", "signal": "end", "kind": "curve"}));
        let answer = service.execute(json!({"id": 4, "action": "run", "owner": "scan",
            "commit": [{"signal": "end", "ordinal": 0, "origin": [0, 4], "values": [30.0, null], "sigma": [3.0, null]}]}));
        assert_eq!(answer.message["type"], "state", "{}", answer.message);
        assert!(answer.message["panels"][0]["error"].is_null(), "{}", answer.message["panels"][0]);
    }

    /// A region drawn on a panel is told with the state of the command that drew it -- the panel, the signal it shows
    /// and the region in the runtime's words (`selection_document`) --, once; its removal as null; nothing otherwise.
    #[test]
    fn a_panels_region_is_told_with_the_state_of_the_command_that_drew_it() {
        let mut service = Service::new();
        service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
        let scan = json!({"axes": [{"port": "a", "identity": "a", "label": "a Δ", "unit": "MHz", "values": [1.0, 2.0, 3.0, 4.0]}]});
        let signal = json!({"signal": "end", "storage": "finite", "repeat": [], "point": [], "scan": scan,
            "cell": [{"id": "axis", "name": "axis", "role": "site", "labels": ["Total"]}], "value": {"name": "T", "unit": "uK"}});
        service.execute(json!({"id": 2, "action": "run", "owner": "scan", "begin": {"record": {}, "signals": [signal]}}));
        for row in 0..4 {
            let point = service.execute(json!({"id": 2, "action": "run", "owner": "scan", "commit": [{"signal": "end", "ordinal": row, "origin": [0, row], "values": [row as f64]}]}));
            assert_eq!(point.message["type"], "state", "{}", point.message);
        }
        service.execute(json!({"id": 2, "action": "run", "owner": "scan", "seal": {}}));
        let placed = service.execute(json!({"id": 3, "action": "add_panel", "panel": "end", "signal": "end", "kind": "curve",
            "target": {"semantic": {"kind": "curve", "fate:point:scan.a": "x", "fate:cell_data:axis": "group"}, "parameters": {}, "size": "2x4"}}));
        assert!(placed.message.get("selections").is_none(), "{}", placed.message);
        let region = |selectors: Value| json!({"id": 4, "action": "configure", "panel": "end", "selectors": selectors});
        let drawn = service.execute(region(json!([{"kind": "x_range", "value": [1.5, 3.5], "facet_index": null, "revision": 1}])));
        let told = &drawn.message["selections"];
        assert_eq!((&told[0]["panel"], &told[0]["signal"], &told[0]["selection"]["selector_kind"]), (&json!("end"), &json!("end"), &json!("x_range")), "{}", drawn.message);
        assert_eq!(told[0]["selection"]["ranges"][0]["axis"], "scan.a");
        assert_eq!((told[0]["selection"]["ranges"][0]["lower"].as_f64(), told[0]["selection"]["ranges"][0]["upper"].as_f64()), (Some(1.5), Some(3.5)));
        assert!(service.execute(json!({"id": 5, "action": "sync_panels"})).message.get("selections").is_none(), "an unchanged region is not told again");
        let gone = service.execute(region(json!([])));
        assert_eq!(gone.message["selections"], json!([{"panel": "end", "signal": "end", "selection": null}]), "{}", gone.message);
    }

    /// A box dragged on a scan's curve with the pointer, as the page sends it, is told as the x range it spans, on the
    /// scan's axis; a drag along x alone draws a box of no height, which is nothing.
    #[test]
    fn a_box_dragged_on_a_scan_curve_is_told_as_its_x_range() {
        let mut service = Service::new();
        service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
        let scan = json!({"axes": [{"port": "a", "identity": "a", "label": "a Δ", "unit": "MHz", "values": [1.0, 2.0, 3.0, 4.0]}]});
        let signal = json!({"signal": "end", "storage": "finite", "repeat": [], "point": [], "scan": scan,
            "cell": [{"id": "axis", "name": "axis", "role": "site", "labels": ["Total"]}], "value": {"name": "T", "unit": "uK"}});
        service.execute(json!({"id": 2, "action": "run", "owner": "scan", "begin": {"record": {}, "signals": [signal]}}));
        for row in 0..4 { service.execute(json!({"id": 2, "action": "run", "owner": "scan", "commit": [{"signal": "end", "ordinal": row, "origin": [0, row], "values": [1.0]}]})); }
        service.execute(json!({"id": 2, "action": "run", "owner": "scan", "seal": {}}));
        let placed = service.execute(json!({"id": 3, "action": "add_panel", "panel": "end", "signal": "end", "kind": "curve",
            "target": {"semantic": {"kind": "curve", "fate:point:scan.a": "x", "fate:cell_data:axis": "group"}, "parameters": {}, "size": "2x4"}}));
        let axes = placed.message["panels"][0]["axes"][0].clone();
        let mut id = 10;
        let mut drag = |service: &mut Service, y1: f64| -> Value {
            let mut told = Value::Null;
            for (event, x, y) in [("press", 0.35, 0.3), ("move", 0.45, 0.4), ("move", 0.55, 0.5), ("move", 0.65, y1), ("release", 0.65, y1)] {
                id += 1;
                let answer = service.execute(json!({"id": id, "action": "pointer", "panel": "end", "event": event, "x": x, "y": y, "axes": axes.clone(),
                    "button": "left", "buttons": if event == "release" { json!([]) } else { json!(["left"]) }, "modifiers": [], "time": id as f64}));
                assert_eq!(answer.message["type"], "state", "{}", answer.message);
                if let Some(selections) = answer.message.get("selections") { told = selections.clone(); }
            }
            told
        };
        assert_eq!(drag(&mut service, 0.3), Value::Null, "a box of no height is nothing");
        let told = drag(&mut service, 0.7);
        assert_eq!((&told[0]["panel"], &told[0]["selection"]["plot_kind"], &told[0]["selection"]["selector_kind"]), (&json!("end"), &json!("curve"), &json!("x_range")), "{told}");
        let range = &told[0]["selection"]["ranges"][0];
        assert_eq!(range["axis"], "scan.a");
        let (lower, upper) = (range["lower"].as_f64().unwrap(), range["upper"].as_f64().unwrap());
        assert!(1.0 < lower && lower < upper && upper < 4.0, "{range}");
    }

    /// An event's `record` is its event record, registered fields alone; a curve against the signal's Point axis
    /// reads its `sample_marks` over every event of the read, as x spans half way to the neighbouring samples.
    #[test]
    fn an_events_sample_marks_reach_its_curve_as_spans() {
        use crate::projection::model::MarkedRows;
        use crate::projection::output::SampleMarks;
        let mut service = Service::new();
        service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
        service.execute(json!({"id": 2, "action": "run", "owner": "scan", "begin": {"record": {}, "signals": [trace("finite")]}}));
        let marks = [None, Some(json!({"sample_marks": {"beyond": [[1, 1]]}})), Some(json!({"sample_marks": {"unread": [[2, 2]]}}))];
        for (point, record) in marks.iter().enumerate() {
            let mut event = json!({"signal": "populations", "ordinal": point, "origin": [0, point], "values": [0.5, 0.5]});
            if let Some(record) = record { event["record"] = record.clone(); }
            let answer = service.execute(json!({"id": 3 + point, "action": "run", "owner": "scan", "commit": [event]}));
            assert_eq!(answer.message["type"], "state", "{}", answer.message);
        }
        let refused = service.execute(json!({"id": 9, "action": "run", "owner": "scan",
            "commit": [{"signal": "populations", "ordinal": 3, "origin": [0, 0], "values": [0.5, 0.5], "record": {"note": "unregistered"}}]}));
        assert_eq!(refused.message["type"], "error", "{}", refused.message);
        let signal = &service.runtime().signals()[0];
        let read = service.runtime().read_views(&[(signal.generation.clone(), signal.signal.clone(), None)]).remove(0).unwrap();
        let source = crate::projection::Source::from_read(&read).unwrap();
        assert_eq!(source.marked_rows(3), MarkedRows { beyond: vec![1], unread: vec![2] });
        // The time axis is 0, 1, 2 µs: the middle sample's span is half way to each side, the last's ends at itself.
        assert_eq!((SampleMarks::spans(&[0.0, 1.0, 2.0], &[1]), SampleMarks::spans(&[0.0, 1.0, 2.0], &[2])), (vec![[0.5, 1.5]], vec![[1.5, 2.0]]));
        // Neighbours are the nearest coordinates whatever the rows' order; touching spans are one.
        assert_eq!(SampleMarks::spans(&[3.0, 0.0, 1.0, 2.0], &[2, 3]), vec![[0.5, 2.5]]);
    }

    #[test]
    fn a_programs_query_is_answered_in_the_state() {
        let mut service = Service::new().answering(Box::new(|command| (command["action"] == "double").then(|| command["x"].as_f64().map(|x| json!(2.0 * x)).ok_or("x must be a number".to_owned()))));
        service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
        let answer = service.execute(json!({"id": 2, "action": "double", "x": 4.0}));
        assert_eq!((&answer.message["type"], &answer.message["result"], &answer.message["panels"]), (&json!("state"), &json!(8.0), &json!([])), "{}", answer.message);
        assert_eq!(service.execute(json!({"id": 3, "action": "double"})).message, json!({"type": "error", "request": 3, "error": "x must be a number"}));
        assert!(service.execute(json!({"id": 4, "action": "sync_panels"})).message["result"].is_null());
    }

    #[test]
    fn a_refused_command_says_why_and_changes_nothing() {
        let mut service = Service::new();
        let refused = service.execute(json!({"id": 7, "action": "order_panels", "order": []}));
        assert_eq!(refused.message, json!({"type": "error", "request": 7, "error": "Unknown command \"order_panels\""}));
        let short = service.execute(json!({"id": 8, "action": "run", "owner": "atom", "begin": {"record": {}, "signals": [trace("latest")]},
            "commit": [{"signal": "populations", "ordinal": 0, "values": [1.0]}]}));
        assert_eq!(short.message["error"], "An event carries 1 values; its signal's shape holds 6");
    }
}
