//! A recording plugin host and application for the workbench's own tests.
use std::cell::RefCell;
use std::rc::Rc;

use serde_json::{Value, json};

use crate::apparatus::Reread;
use crate::{Event, Host, Lane, PanelContent, Plugins, RunSpec, SignalInfo, TypeCatalog, Work};

thread_local! {
    /// Work handed off and facts its starts produced, until a test lets them land (`settle`):
    /// each test runs on its own thread.
    static HANDED: RefCell<(Vec<(u64, Lane, Work)>, Vec<Event>)> = RefCell::default();
}

/// The work handed off and the facts produced since, taken.
pub fn handed() -> (Vec<(u64, Lane, Work)>, Vec<Event>) { HANDED.with(|handed| std::mem::take(&mut *handed.borrow_mut())) }

#[derive(Default)]
/// What the fake plugin host was asked: calls in words, runs started and orders to follow, queries and calls
/// with their arguments, acquisitions answered, and every open with the parameters it was handed.
pub struct Calls(pub Vec<String>, pub Vec<RunSpec>, pub Vec<(String, u64, Value)>, pub Vec<(String, u64, Result<Value, String>)>, pub Vec<(String, Value)>);

pub struct FakePlugins { pub calls: Rc<RefCell<Calls>>, pub catalog: Value }

/// A plugin host whose discovery answers when `ready` is set: until then it has no types.
pub struct LatePlugins { pub plugins: FakePlugins, pub ready: Rc<std::cell::Cell<bool>> }

impl Plugins for LatePlugins {
    fn catalog(&mut self) -> TypeCatalog {
        if self.ready.get() { self.plugins.catalog() } else { TypeCatalog::from_describe(&json!({"protocol": [1, 0], "types": [], "errors": []})).unwrap() }
    }
    fn discovering(&self) -> bool { !self.ready.get() }
    fn open(&mut self, instance: &str, type_id: &str, parameters: &Value, context: &Value) { self.plugins.open(instance, type_id, parameters, context) }
    fn close(&mut self, instance: &str) { self.plugins.close(instance) }
    fn query(&mut self, instance: &str, ticket: u64, name: &str, args: &Value) { self.plugins.query(instance, ticket, name, args) }
    fn call(&mut self, instance: &str, ticket: u64, op: &str, params: &Value) { self.plugins.call(instance, ticket, op, params) }
    fn start(&mut self, run: &RunSpec) { self.plugins.start(run) }
    fn follow(&mut self, run: &RunSpec) -> Result<u64, String> { self.plugins.follow(run) }
    fn unfollow(&mut self, instance: &str) { self.plugins.unfollow(instance) }
    fn adopt(&mut self, run: &str, instance: &str, hosted: &str) { self.plugins.adopt(run, instance, hosted) }
    fn stop(&mut self, run: &str) { self.plugins.stop(run) }
    fn answer(&mut self, run: &str, request: &str, response: Option<&Value>) { self.plugins.answer(run, request, response) }
    fn acquired(&mut self, run: &str, ticket: u64, result: Result<Value, String>) { self.plugins.acquired(run, ticket, result) }
    fn discover(&mut self, ticket: u64, type_id: &str, excluded: &[String]) { self.plugins.discover(ticket, type_id, excluded) }
    fn resolve(&mut self, ticket: u64, instance: &str, type_id: &str, parameters: &Value, excluded: &[String]) { self.plugins.resolve(ticket, instance, type_id, parameters, excluded) }
    fn publish(&mut self, ticket: u64, instance: &str, role: &str, published: bool) { self.plugins.publish(ticket, instance, role, published) }
    fn work(&mut self, ticket: u64, lane: Lane, work: Work) { self.plugins.work(ticket, lane, work) }
    fn restart_port(&mut self, ticket: u64, port: &str) { self.plugins.restart_port(ticket, port) }
}

impl Plugins for FakePlugins {
    fn catalog(&mut self) -> TypeCatalog { TypeCatalog::from_describe(&self.catalog).unwrap() }
    fn open(&mut self, instance: &str, type_id: &str, parameters: &Value, _: &Value) {
        let mut calls = self.calls.borrow_mut();
        calls.0.push(format!("open {instance} {type_id}"));
        calls.4.push((instance.to_owned(), parameters.clone()));
    }
    fn close(&mut self, instance: &str) { self.calls.borrow_mut().0.push(format!("close {instance}")); }
    fn query(&mut self, instance: &str, ticket: u64, name: &str, args: &Value) {
        let mut calls = self.calls.borrow_mut();
        calls.0.push(format!("query {instance} {ticket} {name}"));
        calls.2.push((name.to_owned(), ticket, args.clone()));
    }
    fn call(&mut self, instance: &str, ticket: u64, op: &str, params: &Value) {
        let mut calls = self.calls.borrow_mut();
        calls.0.push(format!("call {instance} {ticket} {op}"));
        calls.2.push((op.to_owned(), ticket, params.clone()));
    }
    fn start(&mut self, run: &RunSpec) {
        let mut calls = self.calls.borrow_mut(); calls.0.push(format!("start {}", run.run)); calls.1.push(run.clone());
        // As the application's start does, before the plugin hears of the run.
        if let Some(folder) = &run.folder {
            let made = match folder.create() {
                Ok(directory) => Event::RunDirectory { run: run.run.clone(), directory },
                Err(error) => Event::RunFinished { run: run.run.clone(), outcome: "failed".into(), error: Some(json!({"message": error})), generation: None },
            };
            HANDED.with(|handed| handed.borrow_mut().1.push(made));
        }
    }
    /// Its number: how many orders were given.
    fn follow(&mut self, run: &RunSpec) -> Result<u64, String> {
        let mut calls = self.calls.borrow_mut();
        calls.0.push(format!("follow {} {}", run.node_id, run.source_signal));
        calls.1.push(run.clone());
        Ok(calls.0.iter().filter(|call| call.starts_with("follow ")).count() as u64)
    }
    fn unfollow(&mut self, instance: &str) { self.calls.borrow_mut().0.push(format!("unfollow {instance}")); }
    fn adopt(&mut self, run: &str, _: &str, hosted: &str) { self.calls.borrow_mut().0.push(format!("adopt {hosted} {run}")); }
    fn stop(&mut self, run: &str) { self.calls.borrow_mut().0.push(format!("stop {run}")); }
    fn answer(&mut self, run: &str, request: &str, response: Option<&Value>) { self.calls.borrow_mut().0.push(format!("answer {run} {request} {}", response.is_some())); }
    fn acquired(&mut self, run: &str, ticket: u64, result: Result<Value, String>) {
        let mut calls = self.calls.borrow_mut();
        calls.0.push(format!("acquired {run} {ticket} {}", result.is_ok()));
        calls.3.push((run.to_owned(), ticket, result));
    }
    fn discover(&mut self, ticket: u64, type_id: &str, excluded: &[String]) {
        let mut calls = self.calls.borrow_mut();
        calls.0.push(format!("discover {ticket} {type_id}"));
        calls.2.push(("discover".into(), ticket, json!({"type_id": type_id, "excluded": excluded})));
    }
    fn resolve(&mut self, ticket: u64, instance: &str, type_id: &str, parameters: &Value, excluded: &[String]) {
        let mut calls = self.calls.borrow_mut();
        calls.0.push(format!("resolve {ticket} {instance} {type_id}"));
        calls.2.push(("resolve".into(), ticket, json!({"instance": instance, "parameters": parameters, "excluded": excluded})));
    }
    fn publish(&mut self, ticket: u64, instance: &str, _: &str, published: bool) { self.calls.borrow_mut().0.push(format!("publish {ticket} {instance} {published}")); }
    fn work(&mut self, ticket: u64, lane: Lane, work: Work) { HANDED.with(|handed| handed.borrow_mut().0.push((ticket, lane, work))); }
    fn restart_port(&mut self, ticket: u64, port: &str) { self.calls.borrow_mut().0.push(format!("restart {ticket} {port}")); }
}

#[derive(Default)]
pub struct FakeHost { pub signals: Vec<SignalInfo>, pub panels: Vec<PanelContent>, pub next: u64,
                      pub schemas: std::collections::BTreeMap<String, (Value, Value)>, pub unsettled: Vec<String> }

impl Host for FakeHost {
    /// The application's table, as the plotting owner states it (`zlc_plot` HANDLERS).
    fn plot_kind(&self, kind: &str) -> Option<crate::PlotKindFacts> {
        let (board, default_window, overlay) = match kind {
            "image" | "facet_grid" => (true, 1, true), "curve" | "histogram" | "point_map" => (true, 1, false),
            "rolling" => (true, 100, false), "pulse_timeline" => (false, 1, false), _ => return None,
        };
        Some(crate::PlotKindFacts { board, default_window, overlay })
    }
    fn signals(&self) -> Vec<SignalInfo> { self.signals.clone() }
    fn panels(&self) -> Vec<PanelContent> { self.panels.clone() }
    fn reserve_panel_ids(&mut self, count: usize) -> Vec<String> {
        (0..count).map(|_| { self.next += 1; format!("panel-{}", self.next) }).collect()
    }
    fn add_panel(&mut self, panel: &str, signal: &str, kind: &str, window: u64, target: Value) -> Result<String, String> {
        let panel = if panel.is_empty() { self.reserve_panel_ids(1).remove(0) } else { panel.to_owned() };
        self.panels.push(PanelContent { panel: panel.clone(), signal: signal.into(), kind: kind.into(), window, target, outputs: Vec::new() });
        Ok(panel)
    }
    fn close_panel(&mut self, panel: &str) { self.panels.retain(|content| content.panel != panel); }
    fn settled(&self, signal: &str) -> bool { !self.unsettled.iter().any(|unsettled| unsettled == signal) }
    fn schemas(&self, signal: &str) -> Option<(Value, Value)> { self.schemas.get(signal).cloned() }
}

/// A camera, a sequencer with a coil output, a camera measurement, an
/// occupancy processor and a scan task that acquires through the measurement.
pub fn catalog() -> Value {
    json!({"protocol": [2, 0], "configuration_schemas": {"simulation": [
        {"name":"image_shape_yx","type":"pair","label":"Image shape","default":[372,460]},
        {"name":"grid_shape_yx","type":"pair","label":"Trap grid","default":[5,7]},
        {"name":"seed","type":"int","label":"Seed","default":0,"minimum":0},
        {"name":"world_profile","type":"str","label":"Profile","default":""}
    ]}, "errors": [{"module": "zlc_atom.devices.camera.pylon.device_types", "error": "No module named pypylon"}], "types": [
        {"type_id": "camera.virtual_mot", "kind": "device", "family": "camera", "label": "Virtual MOT camera", "simulation": true,
         "capabilities": ["camera.adapter"], "parameters": [{"name": "exposure_seconds", "type": "float", "label": "Exposure", "default": 0.1, "minimum": 0.0}],
         "commands": [{"name": "editor_send", "summary": "Send the draft", "drives": true, "params": [], "input_schema": {"type": "object"}},
                      {"name": "editor_save", "summary": "Save the draft", "params": [{"name": "path", "type": "str", "label": "File", "required": true}],
                       "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}, "file": {"param": "path", "direction": "write"}},
                      {"name": "editor_state", "summary": "The draft", "read_only": true, "params": [], "input_schema": {"type": "object", "properties": {}}}]},
        {"type_id": "sequencer.virtual", "kind": "device", "family": "sequencer", "label": "Virtual sequencer", "simulation": true,
         "capabilities": ["sequencer.streamer"], "physical_outputs": [{"name": "mot_coils"}], "parameters": []},
        {"type_id": "camera_measurement", "kind": "node", "label": "Camera measurement", "parameters": [
            {"name": "repeat", "type": "int", "label": "Repeat", "default": 0},
            {"name": "frames_per_cycle", "type": "int", "label": "Frames per cycle", "default": 1, "minimum": 1}],
         "node": {"node_kind": "measurement", "outputs": [{"name": "frames", "contract": "zlc.camera.frames"}], "reports_ready": true,
                  "devices": [{"capability": "camera.adapter", "argument": "camera", "protected_fields": ["exposure_seconds"]}],
                  "previews": [{"output": "frames", "plot_kind": "facet_grid"}]}},
        {"type_id": "occupancy", "kind": "node", "label": "Occupancy", "parameters": [{"name": "model_kind", "type": "str", "label": "Model", "default": "default"},
            {"name": "post_selection", "type": "bool", "label": "Post-selection", "default": false}],
         "node": {"node_kind": "processor", "inputs": [{"name": "frames", "contract": null, "delivery": "exact"}], "replaces": {"post_selected_occupancy": {"post_selection": true}},
                  "outputs": [{"name": "occupied", "contract": "zlc_plot.image-point-overlay-status"}],
                  "artifact_inputs": [{"name": "calibrations", "label": "Calibrations", "frame_claims": true}]}},
        {"type_id": "seamless_scan", "kind": "node", "label": "Seamless scan", "parameters": [
            {"name": "acquisition_logic", "type": "str", "label": "Acquisition", "default": ""},
            {"name": "repeats", "type": "int", "label": "Repeats", "default": 20}],
         "node": {"node_kind": "task", "inputs": [{"name": "signal", "delivery": "exact"}], "outputs": [{"name": "scan"}],
                  "devices": [{"capability": "sequencer.streamer", "argument": "sequencer", "protected_fields": ["program"]}],
                  "acquisition_input": "acquisition_logic", "acquisition_completion": "ready"}}
    ]})
}

mod tests {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use crate::{Event, Workbench, workspace};
    use crate::{Due, Known};
    use zlc_core::control::node_instance;
    use zlc_core::control::Origin;
    use zlc_core::runtime::{Generation, Runtime, Seen};

    fn scratch(name: &str) -> std::path::PathBuf {
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("zlc-workbench-{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn workbench(root: &std::path::Path) -> (Workbench, Rc<RefCell<Calls>>) {
        let calls = Rc::new(RefCell::new(Calls::default()));
        let plugins = FakePlugins { calls: calls.clone(), catalog: catalog() };
        (Workbench::new(root, Box::new(plugins)).unwrap(), calls)
    }

    /// A command's reply: at once, or once the work it handed off has landed.
    fn apply(workbench: &mut Workbench, host: &mut FakeHost, name: &str, params: Value) -> Result<Value, String> {
        workbench.apply(name, &params, &Origin::Operator, 1, host);
        let mut replies = workbench.take_replies();
        if replies.is_empty() { settle(workbench, host); replies = workbench.take_replies(); }
        let result = replies.pop().unwrap().1;
        settle(workbench, host);
        result
    }

    /// Every preparation answered, every handed-off work done and its answer applied, until none is left.
    fn settle(workbench: &mut Workbench, host: &mut FakeHost) {
        loop {
            let tickets: Vec<u64> = workbench.tickets.iter().filter_map(|(ticket, value)| matches!(value, crate::Ticket::Prepare { .. }).then_some(*ticket)).collect();
            for ticket in &tickets { workbench.on_event(Event::Answered { ticket: *ticket, result: Ok(json!({"prepared": format!("test-{ticket}")})) }, host); }
            let (works, events) = handed();
            if tickets.is_empty() && works.is_empty() && events.is_empty() { break; }
            for event in events { workbench.on_event(event, host); }
            for (ticket, _, work) in works { workbench.on_event(Event::Answered { ticket, result: work() }, host); }
        }
    }

    fn event(workbench: &mut Workbench, event: Event, host: &mut FakeHost) {
        workbench.on_event(event, host);
        settle(workbench, host);
    }

    /// The plugin host runs a following processor on the next run of its source: its run here.
    fn round(workbench: &mut Workbench, node: &str, host: &mut FakeHost) -> String { round_of(workbench, node, some_run(), host) }

    /// On that one.
    fn round_of(workbench: &mut Workbench, node: &str, of: Seen, host: &mut FakeHost) -> String {
        let order = workbench.node(node).unwrap().follow.as_ref().unwrap_or_else(|| panic!("{node} follows nothing")).order;
        event(workbench, Event::Followed { instance: node_instance(node), order, hosted: format!("host-{node}"), of }, host);
        workbench.node(node).unwrap().run.clone().unwrap()
    }

    /// A run of `signal` that has published `shots` of it.
    fn acquired(runtime: &Runtime, signal: &str, shots: u64) -> Generation {
        use zlc_core::dataset::{DataBlock, Validity};
        use zlc_core::runtime::{Bundle, Declaration, Input, Storage};
        use zlc_core::schema::{Axis, Coordinates, DatasetSchema, Domain, ValidityContract, ValueSchema};
        use zlc_core::{DType, OwnedBuffer};
        let (one, value) = (Domain::new(vec![1], vec![], vec![]).unwrap(), Axis::new("zlc_data.scalar".into(), "value".into(), "scalar".into(),
            Coordinates::Numeric(OwnedBuffer::from_vec(vec![0_i64]).into()), None, None, None, None).unwrap());
        let schema = DatasetSchema::new(one.clone(), one, Domain::dense(vec![1], vec![value]).unwrap(),
            ValueSchema::new(DType::F64, None, None, ValidityContract::Value).unwrap()).unwrap();
        let run = runtime.begin(signal, vec![Declaration { signal: signal.into(), schema: schema.clone(), storage: Storage::Latest }], json!({})).unwrap();
        for ordinal in 0..shots {
            let data = DataBlock::new(schema.clone(), OwnedBuffer::from_vec(vec![1.0_f64]).into(), Validity::Uniform(true), None).unwrap();
            runtime.commit(&run, &Bundle { inputs: vec![Input::Event { signal: signal.into(), ordinal, data, origin: None, shot_time: None }], metadata: json!({}), parents: vec![] }).unwrap();
        }
        run
    }

    /// The whole of a run of some source, where which one it is makes no difference.
    fn some_run() -> Seen { let runtime = Runtime::new(); let run = acquired(&runtime, "frames", 1); runtime.whole("frames", run.id()) }

    /// Where a call in these words stands among all of them.
    fn at(calls: &Rc<RefCell<Calls>>, line: &str) -> Option<usize> { calls.borrow().0.iter().position(|call| call == line) }

    #[test]
    fn an_apparatus_read_before_discovery_answers_says_only_what_is_true() {
        let root = scratch("late");
        std::fs::write(root.join("apparatus.json"), r#"{"format": "zlc.installation",
            "simulation": {"image_shape_yx": [96, 128], "grid_shape_yx": [5, 7], "seed": 0, "world_profile": ""},
            "devices": [{"instance_id": "camera", "role": "camera", "type_id": "camera.virtual_mot", "parameters": {"exposure_seconds": 0.02}},
                        {"instance_id": "old", "role": "old", "type_id": "camera.gone", "parameters": {}}]}"#).unwrap();
        let ready = Rc::new(std::cell::Cell::new(false));
        let plugins = LatePlugins { plugins: FakePlugins { calls: Rc::default(), catalog: catalog() }, ready: ready.clone() };
        let mut workbench = Workbench::new(&root, Box::new(plugins)).unwrap();
        let mut host = FakeHost::default();
        assert!(workbench.notes.is_empty() && workbench.console_report.1 != "warning", "nothing is known yet: {:?}", workbench.notes);
        assert!(apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap_err().contains("still being discovered"));
        ready.set(true);
        workbench.refresh_catalog();
        settle(&mut workbench, &mut host);
        assert!(workbench.notes.len() == 1 && workbench.notes[0].starts_with("old: device type camera.gone is not installed"), "only what discovery lacks: {:?}", workbench.notes);
        assert!(!workbench.console_report.0.contains("virtual_mot"));
        let applied = apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(applied["opening"], json!(["camera", "old"]));
        assert_eq!(workbench.device_rows()[0]["state"], "opening");
    }

    #[test]
    fn acquisition_controls_offer_names_and_keep_unavailable_references() {
        let root = scratch("acquisition-form");
        let mut catalog = catalog();
        let types = catalog["types"].as_array_mut().unwrap();
        let mut finite = types[2].clone();
        finite["type_id"] = json!("finite");
        finite["node"]["reports_ready"] = json!(false);
        types.push(finite);
        let mut feedback = types[4].clone();
        feedback["type_id"] = json!("feedback");
        feedback["node"]["acquisition_completion"] = json!("terminal");
        feedback["parameters"][0]["required"] = json!(true);
        feedback["parameters"][0]["enabled_when"] = json!(["mode", ["external"]]);
        feedback["parameters"].as_array_mut().unwrap().push(json!({"name": "mode", "type": "str", "default": "external"}));
        types.push(feedback);
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: Rc::default(), catalog })).unwrap();
        let mut host = FakeHost::default();
        for type_id in ["camera_measurement", "finite", "occupancy", "seamless_scan", "feedback"] {
            apply(&mut workbench, &mut host, "add_node", json!({"type_id": type_id})).unwrap();
        }
        let control = |workbench: &Workbench, id: &str| {
            workbench.node_row(workbench.node(id).unwrap(), &[], &FakeHost::default())["form"]["controls"][0].clone()
        };
        let scan = control(&workbench, "seamless_scan");
        assert_eq!(scan["kind"], "choice");
        assert_eq!(scan["allow_none"], false);
        assert_eq!(scan["choices"], json!([["", "None"], ["camera_measurement", "camera_measurement"]]));
        assert_eq!(control(&workbench, "feedback")["choices"].as_array().unwrap().len(), 3);
        assert_eq!(control(&workbench, "feedback")["required"], true);
        apply(&mut workbench, &mut host, "edit_node", json!({"node": "seamless_scan", "values": {"acquisition_logic": "camera_measurement"}})).unwrap();
        workbench.rename_node("camera_measurement", "Imaging camera", &[]).unwrap();
        workbench.rename_node("camera_measurement", "  ", &[]).unwrap();
        assert_eq!(workbench.node("camera_measurement").unwrap().name, "camera_measurement");
        assert!(workbench.rename_node("camera_measurement", "Signals", &[]).is_err());
        let external = SignalInfo { name: "@logic/notebook/value".into(), owner: "notebook".into(), generation: "g".into(), published: true, sealed: false, shape: "".into() };
        assert!(workbench.rename_node("camera_measurement", "Notebook", &[external]).is_err());
        workbench.rename_node("camera_measurement", "Imaging camera", &[]).unwrap();
        let scan = control(&workbench, "seamless_scan");
        assert_eq!(scan["value"], "camera_measurement");
        assert_eq!(scan["choices"][1], json!(["camera_measurement", "Imaging camera"]));
        for selected in ["finite", "occupancy", "seamless_scan", "removed_camera"] {
            apply(&mut workbench, &mut host, "edit_node", json!({"node": "seamless_scan", "values": {"acquisition_logic": selected}})).unwrap();
            let scan = control(&workbench, "seamless_scan");
            assert_eq!(scan["value"], selected);
            assert_eq!(scan["choices"][2], json!([selected, format!("{selected} (unavailable)")]));
            assert!(workbench.node_row(workbench.node("seamless_scan").unwrap(), &[], &FakeHost::default())["issues"].as_array().unwrap()
                .iter().any(|issue| issue.as_str().unwrap().contains("reports ready")));
        }
        apply(&mut workbench, &mut host, "edit_node", json!({"node": "feedback", "values": {"mode": "camera", "acquisition_logic": "removed_camera"}})).unwrap();
        assert_eq!(control(&workbench, "feedback")["enabled"], false);
        assert_eq!(control(&workbench, "feedback")["value"], "removed_camera");
    }

    #[test]
    fn an_apparatus_runs_a_task_through_its_measurement() {
        let root = scratch("run");
        std::fs::write(root.join("apparatus.json"), r#"{"format": "zlc.installation",
            "simulation": {"image_shape_yx": [96, 128], "grid_shape_yx": [5, 7], "seed": 0, "world_profile": ""},
            "devices": [{"instance_id": "mot_camera", "role": "mot_camera", "type_id": "camera.virtual_mot", "parameters": {"exposure_seconds": 0.02, "gone": 1}},
                        {"instance_id": "sequencer", "role": "sequencer", "type_id": "sequencer.virtual", "parameters": {}},
                        {"instance_id": "basler", "role": "basler", "type_id": "camera.pylon", "parameters": {"serial": "x"}}]}"#).unwrap();
        let (mut workbench, calls) = workbench(&root);
        let mut host = FakeHost::default();
        assert!(workbench.notes.iter().any(|note| note.contains("gone is no longer")), "{:?}", workbench.notes);
        let applied = apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(applied["opening"], json!(["mot_camera", "sequencer", "basler"]));
        assert_eq!(workbench.device_rows()[2]["state"], "failed", "an unknown type fails with its reason");
        for device in ["mot_camera", "sequencer"] {
            event(&mut workbench,Event::Opened { instance: device.into(), working_point: json!({}) }, &mut host);
        }
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "seamless_scan", "values": {"acquisition_logic": "camera_measurement"},
            "source_signal": "@logic/camera_measurement/frames"})).unwrap();
        for node in ["camera_measurement", "seamless_scan"] {
            event(&mut workbench,Event::Opened { instance: node_instance(node), working_point: Value::Null }, &mut host);
        }
        assert_eq!(workbench.node("camera_measurement").unwrap().draft.device_keys["camera"], "mot_camera");
        apply(&mut workbench, &mut host, "start_node", json!({"node": "seamless_scan"})).unwrap();
        let spec = calls.borrow().1.last().cloned().unwrap();
        assert_eq!((spec.run.as_str(), spec.devices["sequencer"].as_str()), ("seamless_scan#1", "sequencer"));
        assert_eq!(spec.outputs["scan"], "@logic/seamless_scan/scan");
        let directory = workbench.run("seamless_scan#1").unwrap().directory.clone().unwrap();
        assert!(directory.starts_with(workbench.workspace.today()) && directory.ends_with("seamless_scan"));
        let start = workspace::read_strict(&directory.join("start.json"), "start").unwrap();
        assert_eq!(start["schema"], "zlc.task-start");
        assert_eq!(start["input"]["devices"]["sequencer"], json!({"instance_id": "sequencer", "capability": "sequencer.streamer"}));
        // While the task runs, the board is frozen and only its acquisition starts.
        assert!(apply(&mut workbench, &mut host, "add_node", json!({"type_id": "occupancy"})).unwrap_err().contains("stop the task"));
        assert!(apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap_err().contains("stop the task"));
        event(&mut workbench,Event::RunStarted { run: "seamless_scan#1".into() }, &mut host);
        event(&mut workbench,Event::RunAcquire { run: "seamless_scan#1".into(), ticket: 7, node: "camera_measurement".into(), completion: "ready".into() }, &mut host);
        assert_eq!(calls.borrow().1.last().unwrap().run, "camera_measurement#1");
        let refused = apply(&mut workbench, &mut host, "tune_device", json!({"device": "mot_camera", "field": "exposure_seconds", "value": 0.2}));
        assert!(refused.unwrap_err().contains("exposure_seconds: Protected by camera_measurement"));
        // A command that drives a claimed device is refused (v2 DeviceUseBusy); one that edits its draft is not, its file the workspace's.
        let busy = apply(&mut workbench, &mut host, "device_command", json!({"device": "mot_camera", "command": "editor_send"}));
        assert_eq!(busy.unwrap_err(), "device is in use by camera_measurement");
        workbench.apply("device_command", &json!({"device": "mot_camera", "command": "editor_save", "arguments": {"path": "data/draft.json"}}), &Origin::Operator, 2, &mut host);
        let (op, _, params) = calls.borrow().2.last().cloned().unwrap();
        assert_eq!((op.as_str(), params["name"].as_str()), ("command", Some("editor_save")));
        assert_eq!(params["params"]["path"], json!(root.join("data/draft.json").display().to_string()));
        event(&mut workbench,Event::RunReady { run: "camera_measurement#1".into() }, &mut host);
        assert!(calls.borrow().0.contains(&"acquired seamless_scan#1 7 true".to_owned()));
        // The console's line (v2 _report): a run says "started" when it starts; the Task's status
        // is said when it changes, never again for the same status.
        assert_eq!(workbench.console_report.0, "camera_measurement started");
        let progress = |current| Event::RunProgress { run: "seamless_scan#1".into(), message: "point".into(), current: Some(current), total: Some(3) };
        event(&mut workbench,progress(1), &mut host);
        assert_eq!(workbench.console_report.0, "seamless_scan: point 1/3");
        workbench.console_note("another line".into());
        event(&mut workbench,progress(1), &mut host);
        assert_eq!(workbench.console_report.0, "another line");
        event(&mut workbench,progress(2), &mut host);
        assert_eq!(workbench.console_report.0, "seamless_scan: point 2/3");
        event(&mut workbench,Event::RunRequest { run: "seamless_scan#1".into(), request: json!({"request": "seamless_scan#1:1", "kind": "manual-axis", "title": "Move the knob"}) }, &mut host);
        assert_eq!(workbench.run("seamless_scan#1").unwrap().row()["request"]["kind"], "manual-axis");
        assert!(apply(&mut workbench, &mut host, "answer_request", json!({"node": "seamless_scan", "request": "old", "response": {}})).is_err());
        apply(&mut workbench, &mut host, "answer_request", json!({"node": "seamless_scan", "request": "seamless_scan#1:1", "response": {}})).unwrap();
        apply(&mut workbench, &mut host, "stop_node", json!({"node": "seamless_scan"})).unwrap();
        assert!(calls.borrow().0.ends_with(&["stop seamless_scan#1".to_owned(), "stop camera_measurement#1".to_owned()]));
        apply(&mut workbench, &mut host, "close_device", json!({"device": "sequencer"})).unwrap();
        assert!(!calls.borrow().0.contains(&"close sequencer".to_owned()), "a claimed device closes after its run");
        event(&mut workbench,Event::RunFinished { run: "camera_measurement#1".into(), outcome: "stopped".into(), error: None, generation: None }, &mut host);
        event(&mut workbench,Event::RunFinished { run: "seamless_scan#1".into(), outcome: "stopped".into(), error: None, generation: Some("g".into()) }, &mut host);
        assert!(calls.borrow().0.contains(&"close sequencer".to_owned()));
        let record = workspace::read_strict(&directory.join("run.json"), "run").unwrap();
        assert_eq!((record["schema"].as_str(), record["status"]["state"].as_str()), (Some("zlc.task-run"), Some("stopped")));
        assert_eq!(record["status"]["stop_reason"], "the operator pressed Stop");
        let state = workbench.state(&host);
        assert_eq!(state["logic"][1]["status"], "Draft: Seamless scan needs a sequencer.streamer and this apparatus has none open");
        let runs: Vec<Value> = workbench.list_runs(None).collect();
        assert_eq!((runs[0]["run"].as_str(), runs[1]["state"].as_str()), (Some("camera_measurement#1"), Some("stopped")));
        assert_eq!(workbench.list_runs(Some("seamless_scan")).collect::<Vec<_>>(), runs[1..]);
        assert_eq!(workbench.get_run("seamless_scan#1").unwrap()["record"]["status"], record["status"]);
        assert!(workbench.get_run("seamless_scan#2").is_none());
        assert_eq!(["seamless_scan#1", "seamless_scan#2"].map(|run| workbench.node_of(run)), [Some("seamless_scan"), None]);
    }

    /// A scan's device axes: the editor is offered the bench's tunable devices; a Start
    /// claims the named fields and passes the device as `tunable:<key>`.
    #[test]
    fn a_draft_names_the_devices_it_tunes() {
        let root = scratch("tunes");
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().extend([
            json!({"type_id": "rf.virtual", "kind": "device", "family": "rf", "label": "Virtual RF", "capabilities": ["rf.source"],
                   "physical_outputs": [{"name": "rf_out"}], "parameters": []}),
            json!({"type_id": "device_scan", "kind": "node", "label": "Device scan", "parameters": [{"name": "plan", "type": "text", "label": "Plan", "default": ""}],
                   "node": {"node_kind": "task", "outputs": [], "queries": ["resolve_device_claims", "editor_facts"]}})]);
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "rf.virtual", "instance_id": "rf"})).unwrap();
        apply(&mut workbench, &mut host, "edit_device", json!({"device": "rf", "role": "Trap RF"})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut workbench,Event::Opened { instance: "rf".into(), working_point: json!({"state": "open", "tunable": true}) }, &mut host);
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "device_scan", "values": {"plan": "device:rf:frequency"}})).unwrap();
        event(&mut workbench,Event::Opened { instance: node_instance("device_scan"), working_point: Value::Null }, &mut host);
        let asked = |name: &str| calls.borrow().2.iter().rev().find(|(query, ..)| query == name).cloned().unwrap();
        let (_, ticket, args) = asked("editor_facts");
        assert_eq!(args["devices"]["tunable:rf"]["role"], "Trap RF");
        assert_eq!(args["devices"]["tunable:rf"]["instance"], "rf", "the editor is offered every tunable device");
        assert!(asked("resolve_device_claims").2["devices"].get("tunable:rf").is_none());
        event(&mut workbench,Event::Answered { ticket, result: Ok(json!({"ports": [{"port": "device:rf:frequency"}]})) }, &mut host);
        let state = workbench.state(&host);
        assert_eq!(state["logic"][0]["status"], "Draft: Checking the draft…");
        let (_, ticket, _) = asked("resolve_device_claims");
        event(&mut workbench,Event::Answered { ticket, result: Ok(json!({"tunable:rf": {"instance": "rf", "fields": ["frequency"]}})) }, &mut host);
        let state = workbench.state(&host);
        assert_eq!((&state["logic"][0]["form"]["editor_facts"]["ports"][0]["port"], &state["logic"][0]["can_start"]), (&json!("device:rf:frequency"), &json!(true)));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "device_scan"})).unwrap();
        assert_eq!(calls.borrow().1.last().unwrap().devices["tunable:rf"], "rf");
        let refused = apply(&mut workbench, &mut host, "tune_device", json!({"device": "rf", "field": "frequency", "value": 1.0}));
        assert_eq!(refused.unwrap_err(), "frequency: Protected by device_scan");
        assert_eq!(calls.borrow().1.last().unwrap().device_labels["rf"], "Trap RF");
        // An unnamed field is claimed, not protected: whether it is live-safe, and what it is coupled to, the device
        // says with its fields, which nobody has read yet. The tune asks for them itself and is judged by them.
        workbench.apply("tune_device", &json!({"device": "rf", "field": "amplitude", "value": 1.0}), &Origin::Operator, 90, &mut host);
        assert!(workbench.take_replies().is_empty(), "not refused for what is not known");
        let (_, ticket, args) = asked("fields");
        assert_eq!(args, json!({"units": {}, "reread": false}));
        let row = |name: &str, live: bool, group: Value| json!({"field": {"name": name, "type": "float", "default": 0.0}, "current": 1.0, "live_write": live, "dependency_group": group});
        event(&mut workbench, Event::Answered { ticket, result: Ok(json!([row("frequency", true, json!(["frequency", "phase"])), row("phase", true, json!([])),
            row("amplitude", true, json!([])), row("load", false, json!([]))])) }, &mut host);
        assert_eq!(workbench.take_replies(), [(90, Err("amplitude: Accept risk to edit this unclaimed live-safe field".into()))]);
        for (field, why) in [("phase", "phase: Protected by device_scan"), ("load", "load: Stop the active Logic; this field is not live-writable"),
            ("power", "rf has no field \"power\"")] {
            assert_eq!(apply(&mut workbench, &mut host, "tune_device", json!({"device": "rf", "field": field, "value": 1.0})).unwrap_err(), why);
        }
    }

    /// The unit the operator picks for a field in Device Control is the apparatus's: kept on the
    /// device's row (unsaved until Save), saved and read back, the device opened in it, its scan
    /// ports and run proxy told it, and the bench a run records asks for it -- each entry under the
    /// device's id with its Device Manager name beside it. A window's own default unit is not kept.
    #[test]
    fn a_picked_unit_is_kept_by_the_apparatus_and_everything_recorded_uses_it() {
        let root = scratch("kept-units");
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().extend([
            json!({"type_id": "rf.virtual", "kind": "device", "family": "rf", "label": "Virtual RF", "capabilities": ["rf.source"], "parameters": []}),
            json!({"type_id": "device_scan", "kind": "node", "label": "Device scan", "parameters": [{"name": "plan", "type": "text", "label": "Plan", "default": ""}],
                   "node": {"node_kind": "task", "outputs": [], "queries": ["resolve_device_claims", "editor_facts"]}})]);
        std::fs::write(root.join("apparatus.json"), r#"{"format": "zlc.installation", "simulation": {},
            "devices": [{"instance_id": "rf_1", "role": "Trap RF", "type_id": "rf.virtual", "parameters": {}}]}"#).unwrap();
        let open = |catalog: &Value| {
            let calls = Rc::new(RefCell::new(Calls::default()));
            let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog: catalog.clone() })).unwrap();
            let mut host = FakeHost::default();
            apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
            event(&mut workbench, Event::Opened { instance: "rf_1".into(), working_point: json!({"state": "open", "tunable": true, "snapshot": true}) }, &mut host);
            (workbench, calls, host)
        };
        let read = |calls: &Rc<RefCell<Calls>>, op: &str| calls.borrow().2.iter().rev().find(|(name, ..)| name == op).cloned().unwrap();
        let (mut workbench, calls, mut host) = open(&catalog);
        workbench.apply("read_device", &json!({"device": "rf_1", "units": {"ch1_frequency": "MHz"}}), &Origin::Operator, 2, &mut host);
        assert_eq!(workbench.apparatus_state()["dirty"], false, "a window's default is this session's only");
        workbench.apply("read_device", &json!({"device": "rf_1", "units": {"ch1_power": "mVpp"}, "keep": true}), &Origin::Operator, 3, &mut host);
        assert_eq!(read(&calls, "fields").2, json!({"units": {"ch1_frequency": "MHz", "ch1_power": "mVpp"}}));
        assert_eq!(workbench.apparatus_state()["dirty"], true, "kept on the row, saved with the apparatus");
        assert_eq!(workbench.apparatus_state()["action"], "shut_down", "a kept unit changes nothing the device holds");
        apply(&mut workbench, &mut host, "save_apparatus", json!({"path": "apparatus.json"})).unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(root.join("apparatus.json")).unwrap()).unwrap();
        assert_eq!(saved["devices"][0]["units"], json!({"ch1_power": "mVpp"}));
        assert_eq!((&saved["devices"][0]["instance_id"], &saved["devices"][0]["role"]), (&json!("rf_1"), &json!("Trap RF")), "the key stays the id");

        // Read back: the device opens in the kept unit, and Device Control says it is kept.
        let (mut workbench, calls, mut host) = open(&catalog);
        assert_eq!(workbench.apparatus.draft[0].units, [("ch1_power".to_owned(), "mVpp".to_owned())].into());
        workbench.apply("read_device", &json!({"device": "rf_1"}), &Origin::Operator, 2, &mut host);
        let (_, ticket, params) = read(&calls, "fields");
        assert_eq!(params, json!({"units": {"ch1_power": "mVpp"}}));
        event(&mut workbench, Event::Answered { ticket, result: Ok(json!([
            {"field": {"name": "ch1_power", "type": "float", "label": "CH1 Power", "default": null, "unit": "mVpp"}, "current": 40.0, "live_write": true, "dependency_group": ["ch1_power"]},
            {"field": {"name": "ch1_frequency", "type": "float", "label": "CH1 Frequency", "default": null, "unit": "Hz"}, "current": 8.0e7, "live_write": true, "dependency_group": ["ch1_frequency"]}])) }, &mut host);
        let fields = workbench.device_rows()[0]["fields"].clone();
        assert_eq!((&fields[0]["form"]["unit_kept"], &fields[1]["form"]["unit_kept"]), (&json!(true), &json!(false)));
        // The scan editor's proxy and a run's are told the kept units.
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "device_scan", "values": {"plan": "device:rf_1:ch1_power"}})).unwrap();
        event(&mut workbench, Event::Opened { instance: node_instance("device_scan"), working_point: Value::Null }, &mut host);
        let (_, ticket, args) = read(&calls, "editor_facts");
        assert_eq!((&args["devices"]["tunable:rf_1"]["role"], &args["devices"]["tunable:rf_1"]["units"]), (&json!("Trap RF"), &json!({"ch1_power": "mVpp"})));
        event(&mut workbench, Event::Answered { ticket, result: Ok(json!({"ports": [{"port": "device:rf_1:ch1_power"}]})) }, &mut host);
        let (_, ticket, _) = read(&calls, "resolve_device_claims");
        event(&mut workbench, Event::Answered { ticket, result: Ok(json!({"tunable:rf_1": {"instance": "rf_1", "fields": ["ch1_power"]}})) }, &mut host);
        apply(&mut workbench, &mut host, "start_node", json!({"node": "device_scan"})).unwrap();
        let spec = calls.borrow().1.last().cloned().unwrap();
        assert_eq!((spec.device_labels["rf_1"].as_str(), &spec.device_units["rf_1"]), ("Trap RF", &[("ch1_power".to_owned(), "mVpp".to_owned())].into()));
        // The bench the run records asks the device in the kept unit; its entry is named.
        event(&mut workbench, Event::RunStarted { run: spec.run.clone() }, &mut host);
        event(&mut workbench, Event::RunSnapshot { run: spec.run.clone(), ticket: 101, wait: false }, &mut host);
        let (_, ticket, params) = read(&calls, "snapshot");
        assert_eq!(params, json!({"units": {"ch1_power": "mVpp"}}));
        event(&mut workbench, Event::Answered { ticket, result: Ok(json!({"values": {"ch1_power": 40.0}, "units": {"ch1_power": "mVpp"}})) }, &mut host);
        let bench = calls.borrow().3.iter().rev().find(|(run, id, _)| *run == spec.run && *id == 101).cloned().unwrap().2.unwrap();
        assert_eq!(bench["devices"]["rf_1"], json!({"type_id": "rf.virtual", "role": "Trap RF", "values": {"ch1_power": 40.0}, "units": {"ch1_power": "mVpp"}}));
    }

    /// A node is drawn at once from its type's answers for its default draft (the catalogue's),
    /// before its plugin has started; an edit of one field leaves the others as the newest
    /// answers drew them while the plugin checks it (v2 answered at once): the field the plugin
    /// fills keeps its value and choices, no problem of a half-checked draft shows, and a Start
    /// waits for the check.
    #[test]
    fn a_node_is_drawn_at_once_and_an_edit_keeps_the_other_fields() {
        let root = scratch("recheck");
        let mut catalog = catalog();
        let choices = json!({"window": [["short", "Short"], ["long", "Long"]]});
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "windows", "kind": "node", "label": "Windows", "parameters": [
            {"name": "samples", "type": "int", "label": "Samples", "default": 200},
            {"name": "window", "type": "text", "label": "Window", "default": "", "required": true}],
            "node": {"node_kind": "task", "outputs": [], "queries": ["resolve_defaults", "resolve_field_choices"],
                     "answers": {"resolve_defaults": {"window": "short"}, "resolve_field_choices": choices}}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        let drawn = |workbench: &Workbench, host: &FakeHost| {
            let state = workbench.state(host);
            let row = &state["logic"][0];
            (row["form"]["controls"][1].clone(), row["status"].clone(), row["can_start"].clone())
        };
        let answer = |mut workbench: &mut Workbench, host: &mut FakeHost| for (name, result) in [("resolve_defaults", json!({"window": "short"})),
            ("resolve_field_choices", choices.clone())] {
            let ticket = calls.borrow().2.iter().rev().find(|(query, ..)| query == name).unwrap().1;
            event(&mut workbench,Event::Answered { ticket, result: Ok(result) }, host);
        };
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "windows"})).unwrap();
        let first = drawn(&workbench, &host);
        assert_eq!((&first.0["kind"], &first.0["value"], &first.1), (&json!("choice"), &json!("short"), &json!("not started")));
        event(&mut workbench,Event::Opened { instance: node_instance("windows"), working_point: Value::Null }, &mut host);
        answer(&mut workbench, &mut host);
        assert_eq!(drawn(&workbench, &host), first, "its own answers change nothing its type's had drawn");
        apply(&mut workbench, &mut host, "edit_node", json!({"node": "windows", "values": {"samples": 250}})).unwrap();
        assert_eq!(drawn(&workbench, &host), first, "the window field, the status and Start stay while the plugin checks");
        assert_eq!(apply(&mut workbench, &mut host, "start_node", json!({"node": "windows"})).unwrap()["phase"], "checking");
        answer(&mut workbench, &mut host);
        assert_eq!(calls.borrow().1.len(), 1, "the Start went once the draft was checked");
    }

    /// A reader's `source` fact is its producer's describe_output_frames answer for
    /// that output; a new answer asks the reader again, once its question in flight has landed.
    #[test]
    fn a_reader_is_told_its_source_frames() {
        let root = scratch("frames");
        let mut catalog = catalog();
        let types = catalog["types"].as_array_mut().unwrap();
        types[2]["node"]["queries"] = json!(["describe_output_frames"]);
        types.push(json!({"type_id": "survival", "kind": "node", "label": "Survival", "parameters": [],
            "node": {"node_kind": "processor", "inputs": [{"name": "occupied", "delivery": "exact"}], "outputs": [{"name": "survival"}],
                     "queries": ["editor_facts"]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "survival", "source_signal": "@logic/camera_measurement/frames"})).unwrap();
        for node in ["camera_measurement", "survival"] { event(&mut workbench,Event::Opened { instance: node_instance(node), working_point: Value::Null }, &mut host); }
        let asked = |name: &str| calls.borrow().2.iter().rev().find(|(query, ..)| query == name).cloned().unwrap();
        assert_eq!(asked("editor_facts").2["source"], Value::Null, "nothing answered yet");
        let (_, ticket, args) = asked("describe_output_frames");
        assert_eq!((&args["output_name"], &args["source"]), (&json!("frames"), &Value::Null));
        event(&mut workbench,Event::Answered { ticket, result: Ok(json!(["frame", ["0", "1", "2"]])) }, &mut host);
        assert_eq!(asked("editor_facts").2["source"], Value::Null, "one question of a kind in flight at a time");
        event(&mut workbench, Event::Answered { ticket: asked("editor_facts").1, result: Ok(json!({})) }, &mut host);
        assert_eq!(asked("editor_facts").2["source"], json!(["frame", ["0", "1", "2"]]));
    }

    /// A reader of a whole bundle is told its members' schemas once they publish (v2
    /// `input_bundle`); then its admission check runs, and what it refuses is a draft issue.
    #[test]
    fn a_bundle_reader_is_told_its_members_schemas_and_admits_them() {
        let root = scratch("bundle");
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "derive", "kind": "node", "label": "Derive", "parameters": [],
            "node": {"node_kind": "processor", "inputs": [{"name": "bundle", "delivery": "exact", "select_bundle": true}], "outputs": [],
                     "queries": ["editor_facts", "admit_source"]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "derive", "source_signal": "@logic/camera_measurement/frames"})).unwrap();
        workbench.on_runtime(&mut host);
        event(&mut workbench,Event::Opened { instance: node_instance("derive"), working_point: Value::Null }, &mut host);
        let asked = |name: &str| calls.borrow().2.iter().rev().find(|(query, ..)| query == name).cloned();
        assert_eq!(asked("editor_facts").unwrap().2["bundle"], json!([{"name": "frames", "schema": null, "event_schema": null}]));
        assert!(asked("admit_source").is_none(), "nothing to admit before the members publish");
        let issues = |workbench: &Workbench, host: &FakeHost| workbench.state(host)["logic"][1]["issues"].clone();
        let (_, ticket, _) = asked("editor_facts").unwrap();
        event(&mut workbench,Event::Answered { ticket, result: Ok(json!({"editor": "derive_variables", "manages": ["variables"]})) }, &mut host);
        assert_eq!(issues(&workbench, &host), json!([]), "the unasked check holds nothing");
        host.signals.push(SignalInfo { name: "@logic/camera_measurement/frames".into(), generation: "g1".into(), owner: "camera_measurement".into(), published: true, sealed: false, shape: String::new() });
        host.schemas.insert("@logic/camera_measurement/frames".into(), (json!({"tree": "run"}), json!({"tree": "event"})));
        workbench.on_runtime(&mut host);
        let expected = json!([{"name": "frames", "schema": {"tree": "run"}, "event_schema": {"tree": "event"}}]);
        assert_eq!(asked("editor_facts").unwrap().2["bundle"], expected);
        let (_, ticket, args) = asked("admit_source").unwrap();
        assert_eq!(args["bundle"], expected);
        event(&mut workbench,Event::Answered { ticket, result: Ok(json!(["bad · term 2: and needs booleans"])) }, &mut host);
        assert!(issues(&workbench, &host).as_array().unwrap().iter().any(|issue| issue == "bad · term 2: and needs booleans"));
        let (_, ticket, _) = asked("editor_facts").unwrap();
        event(&mut workbench, Event::Answered { ticket, result: Ok(json!({"editor": "derive_variables", "manages": ["variables"]})) }, &mut host);
        // Each launch of the source's producer is a new generation with the schemas it had: the
        // reader is told nothing new, so nothing is asked of it (nor, through an editor, of the bench).
        let count = || calls.borrow().2.len();
        let before = count();
        for generation in ["g2", "g3", "g4"] {
            host.signals[0].generation = generation.into();
            workbench.on_runtime(&mut host);
        }
        assert_eq!(count(), before, "a publication with the same schemas asks nothing");
        // A schema that changes is told, to the queries that read the bundle only.
        host.schemas.insert("@logic/camera_measurement/frames".into(), (json!({"tree": "run2"}), json!({"tree": "event"})));
        host.signals[0].generation = "g5".into();
        workbench.on_runtime(&mut host);
        let asked: Vec<String> = calls.borrow().2[before..].iter().map(|(query, ..)| query.clone()).collect();
        assert_eq!(asked, ["editor_facts", "admit_source"]);
    }

    /// An edit of a bundle reader's source asks its readers once, with the bundle of the
    /// source it now names (not first with the old source's, then again).
    #[test]
    fn a_source_edit_asks_a_bundle_reader_once_with_the_new_bundle() {
        let root = scratch("bundle-edit");
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "derive", "kind": "node", "label": "Derive", "parameters": [],
            "node": {"node_kind": "processor", "inputs": [{"name": "bundle", "delivery": "exact", "select_bundle": true}], "outputs": [],
                     "queries": ["editor_facts", "admit_source"]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement", "node_id": "next_camera"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "derive", "source_signal": "@logic/camera_measurement/frames"})).unwrap();
        for (owner, schema) in [("camera_measurement", "a"), ("next_camera", "b")] {
            let signal = format!("@logic/{owner}/frames");
            host.signals.push(SignalInfo { name: signal.clone(), generation: owner.into(), owner: owner.into(), published: true, sealed: false, shape: String::new() });
            host.schemas.insert(signal, (json!({"tree": schema}), json!({"tree": "event"})));
        }
        let bundle = |schema: &str| json!([{"name": "frames", "schema": {"tree": schema}, "event_schema": {"tree": "event"}}]);
        let told = |from: usize| calls.borrow().2[from..].iter().filter(|(query, ..)| query == "editor_facts" || query == "admit_source")
            .map(|(query, _, args)| (query.clone(), args["bundle"].clone())).collect::<Vec<_>>();
        // Opened before any runtime turn built its bundle: asked once, with it.
        event(&mut workbench, Event::Opened { instance: node_instance("derive"), working_point: Value::Null }, &mut host);
        assert_eq!(told(0), [("editor_facts".to_owned(), bundle("a")), ("admit_source".to_owned(), bundle("a"))]);
        for query in ["editor_facts", "admit_source"] { event(&mut workbench, Event::Answered { ticket: asked(&calls, query), result: Ok(json!([])) }, &mut host); }
        let before = calls.borrow().2.len();
        apply(&mut workbench, &mut host, "edit_node", json!({"node": "derive", "source_signal": "@logic/next_camera/frames"})).unwrap();
        workbench.on_runtime(&mut host);
        assert_eq!(told(before), [("editor_facts".to_owned(), bundle("b")), ("admit_source".to_owned(), bundle("b"))]);
    }

    /// A relaunch of a bundle reader's source is no change of what it reads: between the old
    /// run and the new one's first event the member is absent, then has not published, and
    /// neither asks the reader anything (lab 2026-11-12: two editor_facts per relaunch of the
    /// scan's source, each re-reading the bench's devices). A relaunch with other schemas
    /// asks once, as soon as they are known.
    #[test]
    fn a_relaunch_of_the_source_asks_a_bundle_reader_nothing() {
        let root = scratch("bundle-relaunch");
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "derive", "kind": "node", "label": "Derive", "parameters": [],
            "node": {"node_kind": "processor", "inputs": [{"name": "bundle", "delivery": "exact", "select_bundle": true}], "outputs": [],
                     "queries": ["editor_facts", "admit_source"]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        let signal = "@logic/camera_measurement/frames";
        let run = |generation: &str, published: bool| SignalInfo { name: signal.into(), generation: generation.into(), owner: "camera_measurement".into(),
            published, sealed: false, shape: String::new() };
        let bundle = |schema: &str| json!([{"name": "frames", "schema": {"tree": schema}, "event_schema": {"tree": "event"}}]);
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "derive", "source_signal": signal})).unwrap();
        host.signals = vec![run("g1", true)];
        host.schemas.insert(signal.into(), (json!({"tree": "run"}), json!({"tree": "event"})));
        workbench.on_runtime(&mut host);
        event(&mut workbench, Event::Opened { instance: node_instance("derive"), working_point: Value::Null }, &mut host);
        let told = |from: usize| calls.borrow().2[from..].iter().map(|(query, _, args)| (query.clone(), args["bundle"].clone())).collect::<Vec<_>>();
        assert_eq!(told(0), [("editor_facts".to_owned(), bundle("run")), ("admit_source".to_owned(), bundle("run"))]);
        for query in ["editor_facts", "admit_source"] { event(&mut workbench, Event::Answered { ticket: asked(&calls, query), result: Ok(json!([])) }, &mut host); }
        let before = calls.borrow().2.len();
        // The old run retires (the member is absent), the new one begins (no event yet), then publishes.
        let relaunch = |workbench: &mut Workbench, host: &mut FakeHost, generation: &str, schema: &str, early: bool| {
            host.signals.clear(); host.schemas.clear();
            workbench.on_runtime(host);
            if early {
                host.signals = vec![run(generation, false)];
                host.schemas.insert(signal.into(), (json!({"tree": schema}), Value::Null));
                workbench.on_runtime(host);
            }
            host.signals = vec![run(generation, true)];
            host.schemas.insert(signal.into(), (json!({"tree": schema}), json!({"tree": "event"})));
            workbench.on_runtime(host);
        };
        relaunch(&mut workbench, &mut host, "g2", "run", true);
        relaunch(&mut workbench, &mut host, "g3", "run", false);
        assert_eq!(told(before), [], "a relaunch with the schemas it had asks nothing");
        relaunch(&mut workbench, &mut host, "g4", "run2", false);
        assert_eq!(told(before), [("editor_facts".to_owned(), bundle("run2")), ("admit_source".to_owned(), bundle("run2"))], "another schema is told once");
    }

    /// A producer asked again (the bench changed) that answers the same frames tells its readers
    /// nothing: they are not asked again for it.
    #[test]
    fn the_same_frames_under_a_new_check_do_not_ask_the_readers_again() {
        let root = scratch("frames-same");
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "derive", "kind": "node", "label": "Derive", "parameters": [],
            "node": {"node_kind": "processor", "inputs": [{"name": "bundle", "delivery": "exact"}], "outputs": [], "queries": ["editor_facts"]}}));
        for item in catalog["types"].as_array_mut().unwrap().iter_mut().filter(|item| item["type_id"] == "camera_measurement") {
            item["node"]["queries"] = json!(["describe_output_frames"]);
        }
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "derive", "source_signal": "@logic/camera_measurement/frames"})).unwrap();
        event(&mut workbench, Event::Opened { instance: node_instance("camera_measurement"), working_point: Value::Null }, &mut host);
        event(&mut workbench, Event::Opened { instance: node_instance("derive"), working_point: Value::Null }, &mut host);
        let frames = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().rev().find(|(query, ..)| query == "describe_output_frames").unwrap().1;
        let editors = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().filter(|(query, ..)| query == "editor_facts").count();
        event(&mut workbench, Event::Answered { ticket: frames(&calls), result: Ok(json!(["frame", ["0", "1"]])) }, &mut host);
        // The reader's question asked before the frames lands; the one told them goes then.
        answer_asked(&mut workbench, &mut host, &calls, "derive", "editor_facts", |_| Ok(json!({})));
        let told = editors(&calls);
        // Asked again (a check), it answers the same frames: the reader is not asked again.
        apply(&mut workbench, &mut host, "check_node", json!({"node": "camera_measurement"})).unwrap();
        event(&mut workbench, Event::Answered { ticket: frames(&calls), result: Ok(json!(["frame", ["0", "1"]])) }, &mut host);
        assert_eq!(editors(&calls), told);
        // Other frames are told.
        apply(&mut workbench, &mut host, "check_node", json!({"node": "camera_measurement"})).unwrap();
        event(&mut workbench, Event::Answered { ticket: frames(&calls), result: Ok(json!(["frame", ["0", "1", "2"]])) }, &mut host);
        assert_eq!(editors(&calls), told + 1);
    }

    /// A whole-bundle input is offered one entry per producer, as v2's `_source_choices`:
    /// a node's outputs as one, a panel's ROI and its fit (two owners) as two.
    #[test]
    fn a_bundle_reader_is_offered_one_entry_per_producer() {
        let root = scratch("bundle_choices");
        let mut catalog = catalog();
        let types = catalog["types"].as_array_mut().unwrap();
        types.push(json!({"type_id": "derive", "kind": "node", "label": "Derive", "parameters": [],
            "node": {"node_kind": "processor", "inputs": [{"name": "bundle", "delivery": "exact", "select_bundle": true}], "outputs": []}}));
        types.push(json!({"type_id": "survey", "kind": "node", "label": "Survey", "parameters": [],
            "node": {"node_kind": "processor", "inputs": [{"name": "frames", "delivery": "exact"}], "outputs": [{"name": "counts"}, {"name": "occupied"}]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls, catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "survey", "source_signal": "@logic/camera_measurement/frames"})).unwrap();
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "derive", "source_signal": "@logic/survey/occupied"})).unwrap();
        let published = |name: &str, generation: &str, owner: &str| SignalInfo { name: name.into(), generation: generation.into(), owner: owner.into(),
            published: true, sealed: false, shape: String::new() };
        host.signals = vec![published("@logic/panel-1/roi_frame", "g2", "panel-1/roi"), published("@logic/panel-1/roi_sum", "g2", "panel-1/roi"),
                            published("@logic/panel-1/center", "g3", "panel-1/fit")];
        workbench.on_runtime(&mut host);
        let state = workbench.state(&host);
        let derive = state["logic"].as_array().unwrap().iter().find(|row| row["type_id"] == "derive").unwrap();
        assert_eq!(derive["form"]["source_choices"], json!([
            ["@logic/camera_measurement/frames", "camera_measurement/frames"],
            ["@logic/survey/occupied", "survey/counts, occupied"],
            ["@logic/panel-1/roi_frame", "panel-1/roi_frame, roi_sum"],
            ["@logic/panel-1/center", "panel-1/center"]]));
        assert_eq!(derive["form"]["source_tree"], Value::Null, "a bundle is offered flat");
    }

    #[test]
    fn a_v2_layout_loads_respelled_and_saves_back() {
        let root = scratch("layout");
        let (mut workbench, _calls) = workbench(&root);
        let mut host = FakeHost { next: 10, ..Default::default() };
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "camera.virtual_mot", "instance_id": "mot_camera"})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut workbench,Event::Opened { instance: "mot_camera".into(), working_point: json!({}) }, &mut host);
        let layout = json!({"format": "zlc.console-board",
            "panels": [
                {"panel_id": "panel-1", "signal": "@logic/camera_measurement/frames", "title": "@logic/camera_measurement/frames", "kind": "facet_grid",
                 "cell_kind": "", "size": "2x2", "interval_ms": 100, "semantic": {}, "display": {"colormap": "viridis"}, "interaction": {"series_lock": null},
                 "fit": {}, "overlay_signal": "@logic/occupancy/occupied", "published_outputs": {},
                 "selector": {"plot_kind": "image", "selector_kind": "area", "drawn": null, "ranges": [
                     {"axis": "camera_measurement.frames.1.spatial-x", "lower": 919.5, "upper": 1007.8, "coordinate_frame": "sensor_pixel_xy", "domain": "cell_data"},
                     {"axis": "camera_measurement.frames.0.spatial-y", "lower": 565.0, "upper": 634.4, "coordinate_frame": "sensor_pixel_xy", "domain": "cell_data"}],
                     "facets": [{"axis": "camera_measurement.frames.frame", "value": 0.0, "domain": "point"}]},
                 "crosshair": {}, "classifier_thresholds": [], "focused_cell": 0},
                {"panel_id": "panel-3", "signal": "@logic/panel-1/roi_frame", "title": "ROI", "kind": "rolling", "size": "2x2", "interval_ms": 200,
                 "semantic": {"reduction": "mean"}, "display": {"window": 40}, "fit": {"model": "gaussian_offset"}, "published_outputs": {"center": true}},
                {"panel_id": "panel-4", "signal": "@logic/panel-9/center", "title": "", "kind": "curve"}],
            "logic": [
                {"node_id": "camera_measurement", "api_name": "camera_measurement", "values": {"repeat": 0, "frames_per_cycle": 2, "photoelectrons": true},
                 "source_signal": "", "device_keys": {"camera": "mot_camera"}, "artifact_inputs": {}, "auto_preview": true},
                {"node_id": "occupancy", "name": "Occupancy", "api_name": "occupancy", "values": {"model_kind": 3},
                 "source_signal": "@logic/camera_measurement/frames", "device_keys": {}, "artifact_inputs": {"calibrations": [{"path": "cal.npz", "frames": ["rest"]}]}}]});
        let path = root.join("layout.json");
        workspace::write_readable(&path, &layout).unwrap();
        let loaded = apply(&mut workbench, &mut host, "load_layout", json!({"path": path})).unwrap();
        assert_eq!(loaded["replaced"], true);
        let notes = workbench.notes.join("\n");
        assert!(notes.contains("Model must be text; the row is kept with that field at its default"), "{notes}");
        assert!(notes.contains("read @logic/panel-9/center, a panel this board does not carry; the connection was dropped"), "{notes}");
        let panels: Vec<(String, String)> = host.panels.iter().map(|panel| (panel.panel.clone(), panel.signal.clone())).collect();
        assert_eq!(panels, [("panel-11".into(), "@logic/camera_measurement/frames".into()), ("panel-12".into(), "@logic/panel-11/roi_frame".into()),
                            ("panel-13".into(), String::new())]);
        assert_eq!(host.panels[0].target["selectors"], json!([{"kind": "area", "value": {"x": [919.5, 1007.8], "y": [565.0, 634.4]}, "facet_index": 0, "revision": 1}]));
        assert_eq!((host.panels[1].window, &host.panels[1].target["parameters"]), (40, &json!({})));
        assert_eq!(workbench.node("camera_measurement").unwrap().draft.values, *json!({"repeat": 0, "frames_per_cycle": 2}).as_object().unwrap());
        assert_eq!(workbench.node("occupancy").unwrap().draft.values["model_kind"], "default");
        assert_eq!(workbench.board.get("panel-12").unwrap().title.as_deref(), Some("ROI"));
        // The Overlay offers the judgements of the image's measurement, and only those.
        let board = &workbench.state(&host)["board"];
        assert_eq!((&board["panels"][0]["overlay_signal"], &board["panels"][0]["form"]["overlay_tree"]),
                   (&json!("@logic/occupancy/occupied"), &json!([{"heading": "Occupancy", "leaves": [
                       {"key": "@logic/occupancy/occupied", "label": "occupied · —", "text": "Occupancy/occupied"}]}])));
        assert!(apply(&mut workbench, &mut host, "set_panel_overlay", json!({"panel": "panel-11", "signal": "@logic/camera_measurement/frames"}))
            .unwrap_err().contains("judges no sites"));
        // Which kinds take an Overlay is the plotting owner's fact, read through the host: a curve takes none.
        host.panels.push(PanelContent { panel: "panel-99".into(), signal: "@logic/camera_measurement/frames".into(), kind: "curve".into(),
                                        window: 1, target: json!({}), outputs: Vec::new() });
        assert!(apply(&mut workbench, &mut host, "set_panel_overlay", json!({"panel": "panel-99", "signal": "@logic/occupancy/occupied"}))
            .unwrap_err().contains("takes no Overlay"));
        host.panels.pop();
        apply(&mut workbench, &mut host, "set_panel_overlay", json!({"panel": "panel-11", "signal": null})).unwrap();
        assert!(workbench.panel_overlays().is_empty());
        apply(&mut workbench, &mut host, "set_panel_overlay", json!({"panel": "panel-11", "signal": "@logic/occupancy/occupied"})).unwrap();
        assert_eq!(workbench.panel_overlays()["panel-11"], "@logic/occupancy/occupied");
        // It publishes of what it makes, and no other name is taken for one of those.
        let mut publish = |outputs: Value| apply(&mut workbench, &mut host, "publish_panel_outputs", json!({"panel": "panel-11", "outputs": outputs}));
        assert_eq!(publish(json!({"roi_mean": false})).unwrap_err(), r#"panel-11 makes no output "roi_mean": it makes none yet"#);
        host.panels[0].outputs = [("roi_mean".into(), "mean".into()), ("roi_sum".into(), "sum".into())].into();
        let mut publish = |outputs: Value| apply(&mut workbench, &mut host, "publish_panel_outputs", json!({"panel": "panel-11", "outputs": outputs}));
        assert_eq!(publish(json!({"roi_mean": false, "gone": true})).unwrap_err(), r#"panel-11 makes no output "gone": it makes roi_mean, roi_sum"#);
        assert_eq!(publish(json!({"roi_mean": false})).unwrap()["published_outputs"], json!({"roi_mean": false}));
        let saved = root.join("saved.json");
        apply(&mut workbench, &mut host, "save_layout", json!({"path": saved})).unwrap();
        let document = workspace::read_strict(&saved, "saved").unwrap();
        assert_eq!(document["panels"][0]["selector"], layout["panels"][0]["selector"], "an unchanged v2 selector is written back as read");
        assert_eq!((document["panels"][1]["panel_id"].as_str(), document["panels"][1]["display"]["window"].as_u64()), (Some("panel-12"), Some(40)));
        assert_eq!(document["panels"][1]["interval_ms"], 200);
        assert_eq!((document["panels"][0]["overlay_signal"].as_str(), document["panels"][1]["overlay_signal"].as_str()), (Some("@logic/occupancy/occupied"), Some("")));
        assert_eq!(document["logic"][1]["artifact_inputs"], layout["logic"][1]["artifact_inputs"]);
    }

    #[test]
    fn a_hardware_scan_asks_every_family_and_says_what_it_could_not_ask() {
        let root = scratch("scan");
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut catalog = catalog();
        for index in [0, 1] { catalog["types"][index]["queries"] = json!(["discover"]); }
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        workbench.apply("discover_devices", &json!({}), &Origin::Operator, 7, &mut host);
        assert!(workbench.take_replies().is_empty(), "the reply waits for every family");
        let asked: Vec<(u64, String)> = calls.borrow().0.iter().filter_map(|call| {
            let mut parts = call.split(' ');
            (parts.next()? == "discover").then_some(())?;
            Some((parts.next()?.parse().ok()?, parts.next()?.to_owned()))
        }).collect();
        assert_eq!(asked.iter().map(|(_, type_id)| type_id.as_str()).collect::<Vec<_>>(), ["camera.virtual_mot", "sequencer.virtual"]);
        assert_eq!(workbench.apparatus_state()["busy"], "scanning hardware");
        assert!(apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap_err().starts_with("hardware scan still running"));
        event(&mut workbench,Event::Answered { ticket: asked[0].0, result: Ok(json!({"found": [{"instance_id": "cam_1", "role": "cam_1",
            "parameters": {"exposure_seconds": 0.05}, "note": "USB 3 port 2"}], "notes": ["VISA lists nothing"]})) }, &mut host);
        event(&mut workbench,Event::Answered { ticket: asked[1].0, result: Err("VISA lists nothing".into()) }, &mut host);
        let (request, reply) = workbench.take_replies().pop().unwrap();
        assert_eq!(request, 7);
        assert_eq!(reply.unwrap()["message"], "discovered 1 device; camera.virtual_mot, sequencer.virtual: VISA lists nothing; camera: No module named pypylon");
        let found = &workbench.apparatus_state()["discovered"][0];
        assert_eq!((found["type_id"].as_str(), found["parameters"]["exposure_seconds"].as_f64()), (Some("camera.virtual_mot"), Some(0.05)));
        // The scan's line on what it found is shown with the find, and stays the scan's: the row added carries none.
        assert_eq!(found["note"], "USB 3 port 2");
        apply(&mut workbench, &mut host, "add_discovered", json!({"instance_id": "cam_1"})).unwrap();
        assert_eq!(workbench.device_rows()[0]["pending"], "add");
        assert!(workbench.apparatus.tree()["devices"][0].get("note").is_none() && !workbench.apparatus.tree().to_string().contains("USB 3 port 2"));
        // Loaded, then left out by another apparatus: its Remove is no refusal, and the scan's Add brings it back as itself.
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut workbench,Event::Opened { instance: "cam_1".into(), working_point: json!({}) }, &mut host);
        std::fs::write(root.join("other.json"), r#"{"format": "zlc.installation", "devices": []}"#).unwrap();
        apply(&mut workbench, &mut host, "load_apparatus", json!({"path": "other.json"})).unwrap();
        assert_eq!(workbench.device_rows()[0]["pending"], "remove");
        apply(&mut workbench, &mut host, "remove_device", json!({"device": "cam_1"})).unwrap();
        apply(&mut workbench, &mut host, "add_discovered", json!({"instance_id": "cam_1"})).unwrap();
        // (other.json's simulation is the defaults: the simulated camera is reopened, not opened twice.)
        assert_eq!(apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap()["opening"], json!([]));
        event(&mut workbench,Event::Closed { instance: "cam_1".into(), error: None }, &mut host);
        event(&mut workbench,Event::Opened { instance: "cam_1".into(), working_point: json!({}) }, &mut host);
        // Lost while open (the computer that publishes it went away): said at once.
        event(&mut workbench,Event::Failed { instance: "cam_1".into(), error: "pc2 withdrew it".into() }, &mut host);
        assert_eq!(workbench.apparatus_state()["report"]["text"], "cam_1 lost: pc2 withdrew it");
    }

    #[test]
    fn a_published_device_is_handed_over_and_a_remote_row_is_its_publishers_type() {
        let root = scratch("bench");
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "remote.device", "kind": "device", "family": "remote", "addable": false,
            "parameters": [{"name": "host", "type": "str", "label": "Fabric host", "default": ""}, {"name": "instance_id", "type": "str", "label": "Published", "default": ""}]}));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "camera.virtual_mot", "instance_id": "mot_camera"})).unwrap();
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "remote.device", "instance_id": "remote_cam", "parameters": {"host": "pc2", "instance_id": "cam"}})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut workbench,Event::Opened { instance: "mot_camera".into(), working_point: json!({}) }, &mut host);
        // Open, a remote row is the type its publisher has: a camera the nodes here can choose.
        event(&mut workbench,Event::Opened { instance: "remote_cam".into(), working_point: json!({"remote": {"publisher": "pc2"},
            "descriptor": {"type_id": "camera.dcam", "kind": "device", "family": "camera", "label": "Hamamatsu camera", "capabilities": ["camera.adapter"]}}) }, &mut host);
        let rows = workbench.device_rows();
        assert_eq!((rows[1]["family"].as_str(), rows[1]["label"].as_str(), rows[1]["publishable"].as_bool()), (Some("camera"), Some("Hamamatsu camera"), Some(false)));
        assert_eq!(rows[0]["publishable"], true);
        assert_eq!(workbench.device_options("camera.adapter").len(), 2);
        assert!(apply(&mut workbench, &mut host, "publish_device", json!({"device": "remote_cam", "published": true})).unwrap_err().contains("already comes from the bench fabric"));
        // Remote on: answered by the fabric, then nothing here uses it.
        workbench.apply("publish_device", &json!({"device": "mot_camera", "published": true}), &Origin::Operator, 9, &mut host);
        let ticket: u64 = calls.borrow().0.iter().rev().find_map(|call| call.strip_prefix("publish ")?.split(' ').next()?.parse().ok()).unwrap();
        event(&mut workbench,Event::Answered { ticket, result: Ok(json!({"port": 18859})) }, &mut host);
        assert_eq!(workbench.take_replies().pop().unwrap(), (9, Ok(json!({"device": "mot_camera", "published": true, "fabric": {"port": 18859}}))));
        assert_eq!(workbench.device_rows()[0]["published"], true);
        for (command, params) in [("tune_device", json!({"device": "mot_camera", "field": "exposure_seconds", "value": 0.2})),
                                  ("close_device", json!({"device": "mot_camera"})), ("read_device", json!({"device": "mot_camera"}))] {
            assert!(apply(&mut workbench, &mut host, command, params).unwrap_err().contains("published on the bench fabric"), "{command}");
        }
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement", "device_keys": {"camera": "mot_camera"}})).unwrap();
        let issues = workbench.node_row(workbench.node("camera_measurement").unwrap(), &[], &FakeHost::default())["issues"].clone();
        assert!(issues.as_array().unwrap().iter().any(|issue| issue.as_str().unwrap().contains("published on the bench fabric")), "{issues}");
        // Remote off: back here.
        workbench.apply("publish_device", &json!({"device": "mot_camera", "published": false}), &Origin::Operator, 10, &mut host);
        let ticket: u64 = calls.borrow().0.iter().rev().find_map(|call| call.strip_prefix("publish ")?.split(' ').next()?.parse().ok()).unwrap();
        event(&mut workbench,Event::Answered { ticket, result: Ok(json!({})) }, &mut host);
        assert_eq!(workbench.device_rows()[0]["published"], false);
        apply(&mut workbench, &mut host, "close_device", json!({"device": "mot_camera"})).unwrap();
    }

    #[test]
    fn the_bundled_recipe_is_offered_and_asks_for_what_it_cannot_choose() {
        let root = scratch("recipes");
        let (mut workbench, _calls) = workbench(&root);
        let mut host = FakeHost::default();
        let recipe = apply(&mut workbench, &mut host, "list_recipes", json!({"name": "trap_lifetime"}));
        assert!(recipe.is_ok(), "{recipe:?}");
        let listed = apply(&mut workbench, &mut host, "list_recipes", json!({})).unwrap();
        assert_eq!(listed["recipes"][0]["name"], "trap_lifetime", "{listed}");
        let recipe = apply(&mut workbench, &mut host, "list_recipes", json!({"name": "trap_lifetime"})).unwrap();
        assert_eq!(recipe["defaults"]["repeats"], 20);
        assert_eq!(recipe["defaults"]["panel_semantic"]["fate:cell_data:calibration.site"], "facet");
        let refused = apply(&mut workbench, &mut host, "run_recipe", json!({"name": "trap_lifetime", "parameters": {"repeats": 2}})).unwrap_err();
        assert_eq!(refused, "Recipe requires explicit parameters: camera, sequencer, pulse_path, calibrations, scan_plan, panel_semantic");
        // A workspace recipe of the same name replaces the bundled one.
        std::fs::create_dir_all(root.join("recipes")).unwrap();
        let bundled = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
        let text = std::fs::read_to_string(bundled.join("trap_lifetime.recipe.json")).unwrap().replace("Per-site trap lifetime", "Lifetime here");
        std::fs::write(root.join("recipes/trap_lifetime.recipe.json"), text).unwrap();
        std::fs::copy(bundled.join("trap_lifetime.layout.json"), root.join("recipes/trap_lifetime.layout.json")).unwrap();
        assert_eq!(apply(&mut workbench, &mut host, "list_recipes", json!({})).unwrap()["recipes"][0]["title"], "Lifetime here");
    }

    #[test]
    fn a_v2_apparatus_loads_entry_by_entry_and_keeps_its_ids() {
        let root = scratch("ids");
        std::fs::write(root.join("apparatus.json"), r#"{"format": "zlc.installation", "simulation": {"seed": 3, "grid_shape_yx": "wide"},
            "devices": [
                {"instance_id": "n100_COM3", "role": "n100_COM3", "type_id": "camera.virtual_mot", "parameters": {"exposure_seconds": -1}},
                {"instance_id": "pump laser #2", "role": "pump laser", "type_id": "camera.virtual_mot", "parameters": {}},
                {"instance_id": "broken", "type_id": "sequencer.virtual", "parameters": {}},
                {"instance_id": "n100_COM3", "role": "again", "type_id": "sequencer.virtual", "parameters": {}},
                {"instance_id": "seq/1", "role": "seq", "type_id": "sequencer.virtual", "parameters": {}},
                {"instance_id": "sequencer", "role": "sequencer", "type_id": "sequencer.virtual", "parameters": {}, "comment": "x"}]}"#).unwrap();
        let (mut workbench, calls) = workbench(&root);
        let mut host = FakeHost::default();
        let ids: Vec<&str> = workbench.apparatus.draft.iter().map(|entry| entry.instance_id.as_str()).collect();
        assert_eq!(ids, ["n100_COM3", "pump laser #2", "sequencer"], "the good entries load, ids as written");
        let (line, severity) = workbench.report.clone();
        assert_eq!(severity, "warning");
        assert!(line.starts_with("3 devices from apparatus.json · 3 not loaded -- device 3: "), "{line}");
        for reason in ["this one has no role", "device 4: n100_COM3 is already used by device n100_COM3", "device 5: device instance_id cannot contain '/'",
                       "n100_COM3: Exposure must be at least 0", "sequencer: comment is not part of a device entry", "simulation: "] {
            assert!(line.contains(reason), "{reason:?} in {line}");
        }
        assert_eq!(workbench.apparatus.draft[0].parameters["exposure_seconds"], json!(0.1), "a refused value is at its default");
        assert_eq!(workbench.apparatus.simulation["seed"], 3);
        // Open, each has its type's commands, run by the device's id as it is written.
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        for device in ["n100_COM3", "pump laser #2", "sequencer"] { event(&mut workbench,Event::Opened { instance: device.into(), working_point: json!({}) }, &mut host); }
        assert_eq!(workbench.device_rows()[1]["commands"], json!(["editor_send", "editor_save", "editor_state"]));
        let mut ask = |workbench: &mut Workbench, name: &str, params: Value| { workbench.apply(name, &params, &Origin::Operator, 9, &mut host); workbench.take_replies().pop().map(|(_, answer)| answer) };
        // Which there are is known here; one is run by its device, which answers.
        assert_eq!(ask(&mut workbench, "device_query", json!({"device": "pump laser #2"})).unwrap().unwrap(), json!({"device": "pump laser #2", "commands": [
            {"command": "editor_send", "summary": "Send the draft"},
            {"command": "editor_save", "summary": "Save the draft", "arguments": {"type": "object", "properties": {"path": {"type": "string"}}}},
            {"command": "editor_state", "summary": "The draft", "reads": true}]}));
        for (name, device, command) in [("device_command", "pump laser #2", "editor_send"), ("device_query", "n100_COM3", "editor_state"), ("device_command", "n100_COM3", "editor_state")] {
            assert!(ask(&mut workbench, name, json!({"device": device, "command": command})).is_none(), "{command} goes to its device");
        }
        let sent: Vec<String> = calls.borrow().0.iter().filter(|call| call.ends_with(" command")).map(|call| call.rsplit_once(' ').unwrap().0.rsplit_once(' ').unwrap().0.to_owned()).collect();
        assert_eq!(sent, ["call pump laser #2", "call n100_COM3", "call n100_COM3"]);
        // A query changes nothing; what a device does not have, or a command does not take, is said.
        for (name, params, why) in [("device_query", json!({"device": "n100_COM3", "command": "editor_send"}), "editor_send does not only read; device_command runs it"),
                                    ("device_command", json!({"device": "n100_COM3", "command": "fire"}), "n100_COM3 has no command \"fire\"; it has editor_send, editor_save, editor_state"),
                                    ("device_command", json!({"device": "sequencer", "command": "fire"}), "sequencer has no commands of its own"),
                                    ("device_command", json!({"device": "seq/1", "command": "fire"}), "seq/1 is not open"),
                                    ("device_command", json!({"device": "n100_COM3", "command": "editor_send", "arguments": {"now": true}}), "editor_send: unknown authoring fields: [\"now\"]"),
                                    ("device_command", json!({"device": "n100_COM3", "command": "editor_save"}), "editor_save: File must be filled in")] {
            assert_eq!(ask(&mut workbench, name, params).unwrap().unwrap_err(), why);
        }
        // An id v2 accepts is accepted when added; a file that is not an apparatus is said on the line.
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "sequencer.virtual", "instance_id": "n100_COM4"})).unwrap();
        assert!(apply(&mut workbench, &mut host, "add_device", json!({"type_id": "sequencer.virtual", "instance_id": " x"})).unwrap_err().contains("surrounding space"));
        std::fs::write(root.join("other.json"), r#"{"format": "zlc.console-board"}"#).unwrap();
        assert!(apply(&mut workbench, &mut host, "load_apparatus", json!({"path": "other.json"})).is_err());
        assert!(workbench.report.0.starts_with("cannot read other.json: "), "{:?}", workbench.report);
    }

    #[test]
    fn a_layout_loads_entry_by_entry() {
        let root = scratch("layout-entries");
        let (mut workbench, _calls) = workbench(&root);
        let mut host = FakeHost::default();
        // A device called as a node of the layout is: both keep their ids (nodes are named apart, as in v2).
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "camera.virtual_mot", "instance_id": "camera_measurement"})).unwrap();
        let layout = json!({"format": "zlc.console-board",
            "panels": [{"panel_id": "panel-1", "kind": "image", "signal": "@logic/camera_measurement/frames", "title": ""},
                       {"panel_id": "panel-2", "kind": "sparkline", "signal": "x"}, {"kind": "curve"}],
            "logic": [{"node_id": "camera_measurement", "api_name": "camera_measurement", "values": {"repeat": "many"}},
                      {"node_id": "mystery", "api_name": "not_a_node"},
                      {"node_id": "occupancy", "api_name": "occupancy", "source_signal": "@logic/camera_measurement/frames", "auto_preview": "yes"},
                      {"node_id": "occupancy2", "api_name": "post_selected_occupancy", "name": "Occupancy"}]});
        workspace::write_readable(&root.join("board.json"), &layout).unwrap();
        let read = apply(&mut workbench, &mut host, "read_layout", json!({"path": "board.json"})).unwrap();
        let nodes: Vec<(&str, &str, &str)> = read["nodes"].as_array().unwrap().iter()
            .map(|node| (node["node_id"].as_str().unwrap(), node["name"].as_str().unwrap(), node["source_signal"].as_str().unwrap())).collect();
        assert_eq!(nodes, [("camera_measurement", "camera_measurement", ""), ("occupancy", "occupancy", "@logic/camera_measurement/frames"),
                           ("occupancy2", "occupancy2", "")]);
        // A type another took over loads as that one, with the values that make it the same node.
        assert_eq!(read["nodes"].as_array().unwrap()[1..].iter().map(|node| (node["type_id"].as_str().unwrap(), node["values"]["post_selection"].as_bool().unwrap()))
            .collect::<Vec<_>>(), [("occupancy", false), ("occupancy", true)]);
        assert_eq!(read["panels"].as_array().unwrap().iter().map(|panel| panel["signal"].as_str().unwrap()).collect::<Vec<_>>(), ["@logic/camera_measurement/frames"]);
        let notes = read["notes"].as_array().unwrap().iter().map(|note| note.as_str().unwrap()).collect::<Vec<_>>().join("\n");
        for said in ["panel entry 2: \"sparkline\" is not a Task Console plot kind; it is left out", "panel entry 3: it requires panel_id; it is left out",
                     "logic entry 2: no logic node named \"not_a_node\"; it is left out",
                     "logic camera_measurement: Repeat", "logic occupancy: its auto_preview \"yes\" cannot be read",
                     "logic occupancy2 is called by its internal ID: Another node is already called “occupancy”."] {
            assert!(notes.contains(said), "{said:?} in\n{notes}");
        }
        // A device and a node may share an id (their plugin instances are named apart); only one
        // of each kind holds it. An apparatus read with the board's ids drops nothing.
        apply(&mut workbench, &mut host, "load_layout", json!({"path": "board.json"})).unwrap();
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "sequencer.virtual", "instance_id": "occupancy"})).unwrap();
        assert_eq!(apply(&mut workbench, &mut host, "add_node", json!({"type_id": "occupancy", "node_id": "camera_measurement"})).unwrap_err(),
                   "camera_measurement is already used by node camera_measurement");
        std::fs::write(root.join("bench.json"), r#"{"format": "zlc.installation", "simulation": {}, "devices": [
            {"instance_id": "occupancy2", "role": "occupancy2", "type_id": "sequencer.virtual", "parameters": {}},
            {"instance_id": "sequencer", "role": "sequencer", "type_id": "sequencer.virtual", "parameters": {}}]}"#).unwrap();
        let loaded = apply(&mut workbench, &mut host, "load_apparatus", json!({"path": "bench.json"})).unwrap();
        assert_eq!(loaded["skipped"], json!([]));
        assert_eq!(workbench.apparatus.draft.iter().map(|entry| entry.instance_id.as_str()).collect::<Vec<_>>(), ["occupancy2", "sequencer"]);
    }

    /// Where a dialog opens, spelled as the shell is handed it (a `/` path is refused there).
    fn opened((folder, name): (std::path::PathBuf, String)) -> (String, String) { (folder.display().to_string(), name) }

    /// A start opens in its folder, else in its kind's folder (only a save keeps its name then),
    /// in native spelling.
    #[test]
    fn a_dialog_opens_in_its_folder_else_in_its_kinds_folder() {
        let root = workspace::Workspace::new(&scratch("dialog-start")).unwrap().root;
        let data = root.join(workspace::DATA);
        let at = |folder: &std::path::Path, name: &str| (folder.display().to_string(), name.to_owned());
        std::fs::create_dir_all(root.join("figs")).unwrap();
        std::fs::write(root.join("figs").join("a.npz"), b"").unwrap();
        let slashed = format!("{}/figs/a.npz", root.display()).replace('\\', "/");
        assert_eq!(opened(workspace::dialog_start(std::path::Path::new(&slashed), &data, false)), at(&root.join("figs"), "a.npz"));
        assert_eq!(opened(workspace::dialog_start(&root.join("figs"), &data, false)), at(&root.join("figs"), ""));
        // A file whose folder is gone (a layout made on another computer), or a day not made yet.
        assert_eq!(opened(workspace::dialog_start(&root.join("gone").join("2026_01_01").join("context.npz"), &data, false)), at(&data, ""));
        assert_eq!(opened(workspace::dialog_start(&data.join("1999_01_01").join("screenshot.png"), &data, true)), at(&data, "screenshot.png"));
        // No start; a kind's folder not made yet gives way to the nearest above it.
        assert_eq!(opened(workspace::dialog_start(std::path::Path::new(""), &data.join("1999_01_01"), false)), at(&data, ""));
    }

    /// Each kind's dialog opens at its own open document, else in its own folder; opening or
    /// saving one kind never moves another's.
    #[test]
    fn each_kind_of_file_dialog_opens_at_its_own_document() {
        let root = scratch("dialogs");
        let (mut workbench, _calls) = workbench(&root);
        let mut host = FakeHost::default();
        let root = workbench.workspace().root.clone();
        let layouts = workbench.workspace().layouts();
        let opens = |workbench: &Workbench, action: &str| {
            let (_, _, save, start, home) = workbench.file_dialog(action).unwrap();
            opened(workspace::dialog_start(&start, &home, save))
        };
        let both = |workbench: &Workbench, kind: &str| (opens(workbench, &format!("load_{kind}")), opens(workbench, &format!("save_{kind}")));
        let at = |folder: &std::path::Path, name: &str| (folder.display().to_string(), name.to_owned());
        let fresh = [(at(&root, ""), at(&root, workspace::APPARATUS)), (at(&layouts, ""), at(&layouts, "layout.json"))];
        assert_eq!([both(&workbench, "apparatus"), both(&workbench, "layout")], fresh);
        // A layout saved elsewhere: its dialogs follow it, the apparatus's stay.
        let boards = root.join("boards");
        std::fs::create_dir_all(&boards).unwrap();
        apply(&mut workbench, &mut host, "save_layout", json!({"path": "boards/mine.json"})).unwrap();
        assert_eq!(both(&workbench, "layout"), (at(&boards, ""), at(&boards, "mine.json")));
        assert_eq!(both(&workbench, "apparatus"), fresh[0]);
        // An apparatus opened from another folder, named with `/` as an MCP client names it: its
        // dialogs follow it, the layout's stay.
        let benches = root.join("benches");
        std::fs::create_dir_all(&benches).unwrap();
        std::fs::write(benches.join("bench.json"), r#"{"format": "zlc.installation", "simulation": {}, "devices": []}"#).unwrap();
        let slashed = format!("{}/bench.json", benches.display()).replace('\\', "/");
        apply(&mut workbench, &mut host, "load_apparatus", json!({"path": slashed})).unwrap();
        assert_eq!(both(&workbench, "apparatus"), (at(&benches, ""), at(&benches, "bench.json")));
        assert_eq!(opens(&workbench, "load_layout"), at(&boards, ""));
        // A cleared board has no layout file: back to the layouts folder.
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "occupancy"})).unwrap();
        apply(&mut workbench, &mut host, "clear_board", json!({})).unwrap();
        assert_eq!(both(&workbench, "layout"), fresh[1]);
        assert!(workbench.file_dialog("save_image").is_none());
    }

    /// v2 DeviceUseBusy: while a device is driven from outside (the Pulse Editor's own pulse on the
    /// sequencer), a start that claims it is refused and stops nothing; once it is free, it starts.
    #[test]
    fn a_start_is_refused_while_an_outside_driver_holds_its_device() {
        let root = scratch("outside_use");
        let (mut workbench, calls) = workbench(&root);
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "camera.virtual_mot", "instance_id": "mot_camera"})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut workbench,Event::Opened { instance: "mot_camera".into(), working_point: json!({}) }, &mut host);
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        event(&mut workbench,Event::Opened { instance: node_instance("camera_measurement"), working_point: Value::Null }, &mut host);
        workbench.device_users().lock().unwrap().insert("mot_camera".into(), "PulseGUI".into());
        assert_eq!(apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap_err(), "device is in use by PulseGUI");
        assert!(calls.borrow().1.is_empty(), "nothing was launched");
        workbench.device_users().lock().unwrap().clear();
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        assert_eq!(calls.borrow().1.len(), 1, "launched once the device is free");
        event(&mut workbench,Event::RunStarted { run: "camera_measurement#1".into() }, &mut host);
        let edited = apply(&mut workbench, &mut host, "edit_node", json!({"node": "camera_measurement", "device_keys": {"camera": "gone"}})).unwrap();
        assert_eq!(edited["draft_revision_before"].as_u64().unwrap() + 1, edited["draft_revision"].as_u64().unwrap(), "an edit says the revision it started from and the one it left");
        assert!(apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).is_err());
        let row = workbench.node_row(workbench.node("camera_measurement").unwrap(), &[], &FakeHost::default());
        assert_eq!(row["state"], "warning");
        assert!(row["status"].as_str().unwrap().contains("Restart refused:"));
        assert_eq!(row["run"]["state"], "running", "the refused restart leaves the old run running");
        assert_eq!(calls.borrow().1.len(), 1);
        let reverted = apply(&mut workbench, &mut host, "revert_node", json!({"node": "camera_measurement"})).unwrap();
        let row = workbench.node_row(workbench.node("camera_measurement").unwrap(), &[], &FakeHost::default());
        assert_eq!(reverted["draft_revision"], row["draft_revision"], "a revert says the revision it left, as an edit does");
        assert_eq!(reverted["draft_revision_before"], edited["draft_revision"], "and the one it started from");
        assert_eq!(row["state"], "running");
        assert!(!row["status"].as_str().unwrap().contains("Restart refused:"));
    }

    /// v2 _replace_board: Clear or Open while a node runs stops it, says so, and replaces the
    /// board once it has stopped (whatever its outcome); a newer request takes the waiting one's place.
    #[test]
    fn a_board_replaced_during_a_run_waits_for_it_to_stop() {
        let root = scratch("replace");
        let (mut workbench, calls) = workbench(&root);
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "camera.virtual_mot", "instance_id": "mot_camera"})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut workbench,Event::Opened { instance: "mot_camera".into(), working_point: json!({}) }, &mut host);
        apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        event(&mut workbench,Event::Opened { instance: node_instance("camera_measurement"), working_point: Value::Null }, &mut host);
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        workspace::write_readable(&root.join("board.json"), &json!({"format": "zlc.console-board", "panels": [],
            "logic": [{"node_id": "occupancy", "api_name": "occupancy", "auto_preview": "yes"}]})).unwrap();
        let refused = apply(&mut workbench, &mut host, "load_layout", json!({"path": "board.json"})).unwrap_err();
        assert_eq!(refused, "Loading this layout needs stop_running=true while Logic is active");
        assert_eq!(workbench.console_report, (refused, "warning"));
        let cleared = apply(&mut workbench, &mut host, "clear_board", json!({"stop_running": true})).unwrap();
        assert_eq!((&cleared["replaced"], &cleared["waiting_for"]), (&json!(false), &json!(["camera_measurement"])));
        assert!(calls.borrow().0.contains(&"stop camera_measurement#1".to_owned()));
        assert_eq!(workbench.console_report.0, "stopping camera_measurement; the board is replaced when they have stopped");
        // What the newer layout could not keep is said at once; the replacement then says only that it is done.
        assert_eq!(apply(&mut workbench, &mut host, "load_layout", json!({"path": "board.json", "stop_running": true})).unwrap()["replaced"], false);
        assert!(workbench.console_report.0.contains("auto_preview \"yes\" cannot be read"), "{:?}", workbench.console_report);
        assert!(workbench.node("camera_measurement").is_some(), "the board waits for the run");
        event(&mut workbench,Event::RunFinished { run: "camera_measurement#1".into(), outcome: "failed".into(), error: None, generation: None }, &mut host);
        assert_eq!(workbench.console_report, ("layout loaded".into(), "task"));
        assert_eq!(workbench.nodes.iter().map(|node| node.id.as_str()).collect::<Vec<_>>(), ["occupancy"]);
    }

    // ------------------------------------------------- guards of the v2 audit (AUDIT_out/workbench.md)

    const RIG: &str = r#"{"format": "zlc.installation", "simulation": {},
      "devices": [{"instance_id": "mot_camera", "role": "mot_camera", "type_id": "camera.virtual_mot", "parameters": {"exposure_seconds": 0.02}},
                  {"instance_id": "sequencer", "role": "sequencer", "type_id": "sequencer.virtual", "parameters": {}}]}"#;

    /// The rig above, Initialized and open.
    fn rig(name: &str, catalog: Value) -> (std::path::PathBuf, Workbench, Rc<RefCell<Calls>>, FakeHost) {
        let root = scratch(name);
        std::fs::write(root.join("apparatus.json"), RIG).unwrap();
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        for device in ["mot_camera", "sequencer"] {
            event(&mut workbench,Event::Opened { instance: device.into(), working_point: json!({"tunable": true}) }, &mut host);
        }
        (root, workbench, calls, host)
    }

    fn add_open_node(mut workbench: &mut Workbench, host: &mut FakeHost, params: Value) {
        let node = apply(workbench, host, "add_node", params).unwrap()["node"].as_str().unwrap().to_owned();
        event(&mut workbench,Event::Opened { instance: node_instance(&node), working_point: Value::Null }, host);
    }

    fn count(calls: &Rc<RefCell<Calls>>, line: &str) -> usize { calls.borrow().0.iter().filter(|call| call.as_str() == line).count() }

    fn asked(calls: &Rc<RefCell<Calls>>, name: &str) -> u64 { calls.borrow().2.iter().rev().find(|(query, ..)| query == name).unwrap().1 }

    /// The plugin answers node `node`'s questions of `name` as it gets them, each from what it is
    /// told (`answer`): the one in flight, then the one that waited for it, until none is asked.
    fn answer_asked(workbench: &mut Workbench, host: &mut FakeHost, calls: &Rc<RefCell<Calls>>, node: &str, name: &str,
                    answer: impl Fn(&Value) -> Result<Value, String>) {
        loop {
            let asked = calls.borrow().2.iter().rev().find(|(query, ticket, _)| query == name
                && matches!(workbench.tickets.get(ticket), Some(crate::Ticket::Query { node: id, .. }) if id == node)).map(|(_, ticket, facts)| (*ticket, facts.clone()));
            let Some((ticket, facts)) = asked else { break };
            event(workbench, Event::Answered { ticket, result: answer(&facts) }, host);
        }
    }

    /// A device a node needs is still opening: no fault of its draft. The row says so and offers
    /// Start, and a Start waits for the device.
    #[test]
    fn a_start_waits_for_a_device_that_is_still_opening() {
        let root = scratch("opening_start");
        std::fs::write(root.join("apparatus.json"), RIG).unwrap();
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut wb = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog: catalog() })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement", "device_keys": {"camera": "mot_camera"}}));
        let row = wb.state(&host)["logic"][0].clone();
        assert_eq!((&row["status"], &row["issues"], &row["can_start"]), (&json!("Draft: mot_camera is still opening"), &json!([]), &json!(true)));
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap()["phase"], "checking");
        assert!(calls.borrow().1.is_empty(), "it waits");
        event(&mut wb, Event::Opened { instance: "mot_camera".into(), working_point: json!({"tunable": true}) }, &mut host);
        assert_eq!(calls.borrow().1.len(), 1, "the device is open: it starts");
    }

    /// What a node's plugin could not answer while its device was opening is not its draft's fault: it is asked again
    /// once the device is open, and a Start given meanwhile waits for that. Asked of an open device, it is.
    #[test]
    fn a_question_that_fails_while_its_device_opens_holds_no_start_back() {
        let root = scratch("opening_question");
        std::fs::write(root.join("apparatus.json"), RIG).unwrap();
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "camera_check", "kind": "node", "label": "Camera check", "parameters": [],
            "node": {"node_kind": "measurement", "outputs": [], "queries": ["resolve_field_availability"],
                     "devices": [{"capability": "camera.adapter", "argument": "camera", "protected_fields": []}]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut wb = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_check", "device_keys": {"camera": "mot_camera"}}));
        let refused = |_: &Value| Err("no open device".to_owned());
        answer_asked(&mut wb, &mut host, &calls, "camera_check", "resolve_field_availability", refused);
        let row = |wb: &Workbench, host: &FakeHost| wb.state(host)["logic"][0].clone();
        assert_eq!((&row(&wb, &host)["issues"], &row(&wb, &host)["can_start"]), (&json!([]), &json!(true)), "{}", row(&wb, &host));
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "camera_check"})).unwrap()["phase"], "checking");
        event(&mut wb, Event::Opened { instance: "mot_camera".into(), working_point: json!({"tunable": true}) }, &mut host);
        assert!(calls.borrow().1.is_empty(), "it is asked again first");
        answer_asked(&mut wb, &mut host, &calls, "camera_check", "resolve_field_availability", |_| Ok(json!({})));
        assert_eq!(calls.borrow().1.len(), 1, "then it starts");
        // The device open, what it cannot answer is the draft's.
        apply(&mut wb, &mut host, "check_node", json!({"node": "camera_check"})).ok();
        answer_asked(&mut wb, &mut host, &calls, "camera_check", "resolve_field_availability", refused);
        assert_eq!(row(&wb, &host)["issues"], json!(["resolve_field_availability: no open device"]));
    }

    /// A layout loads its nodes with their devices named before the devices open: what a node
    /// asked then (its camera not yet open) is asked again once the camera opens, and again when
    /// it fails, so a Start reads the bench as it is now, not as it was while loading.
    #[test]
    fn a_node_asks_again_when_its_device_opens_or_fails() {
        let root = scratch("bench_changed");
        std::fs::write(root.join("apparatus.json"), RIG).unwrap();
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "camera_check", "kind": "node", "label": "Camera check", "parameters": [],
            "node": {"node_kind": "measurement", "outputs": [], "queries": ["resolve_device_claims"],
                     "devices": [{"capability": "camera.adapter", "argument": "camera", "protected_fields": []}]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        let node = apply(&mut workbench, &mut host, "add_node", json!({"type_id": "camera_check", "device_keys": {"camera": "mot_camera"}})).unwrap()["node"]
            .as_str().unwrap().to_owned();
        event(&mut workbench, Event::Opened { instance: node_instance(&node), working_point: Value::Null }, &mut host);
        let last = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().rev().find(|(query, ..)| query == "resolve_device_claims").cloned().unwrap();
        let (_, before, args) = last(&calls);
        assert_eq!(args["devices"]["camera"]["tunable"], false, "asked while the camera is still opening");
        event(&mut workbench, Event::Answered { ticket: before, result: Ok(json!({})) }, &mut host);
        event(&mut workbench, Event::Opened { instance: "mot_camera".into(), working_point: json!({"tunable": true}) }, &mut host);
        let (_, opened, args) = last(&calls);
        assert!(opened > before, "asked again once the camera opened");
        assert_eq!(args["devices"]["camera"]["tunable"], true);
        // The answer to the first question, late, is not taken for the second.
        event(&mut workbench, Event::Answered { ticket: before, result: Err("the camera is not open".into()) }, &mut host);
        assert!(workbench.state(&host)["logic"][0]["issues"].to_string().find("not open").is_none());
        event(&mut workbench, Event::Answered { ticket: opened, result: Ok(json!({})) }, &mut host);
        event(&mut workbench, Event::Failed { instance: "mot_camera".into(), error: "lost".into() }, &mut host);
        assert!(last(&calls).1 > opened, "and again when it failed");
    }

    /// A device opening and the same device open can be told alike (it has said nothing of what it
    /// reads or tunes): a query reads it live, so what it was asked while the camera opened is asked
    /// again once the camera is open, told the same.
    #[test]
    fn a_question_is_asked_again_when_its_device_opens_though_told_the_same() {
        let root = scratch("opened-same");
        std::fs::write(root.join("apparatus.json"), RIG).unwrap();
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "camera_check", "kind": "node", "label": "Camera check", "parameters": [],
            "node": {"node_kind": "measurement", "outputs": [], "queries": ["resolve_device_claims"],
                     "devices": [{"capability": "camera.adapter", "argument": "camera", "protected_fields": []}]}}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_check", "device_keys": {"camera": "mot_camera"}}));
        let last = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().rev().find(|(query, ..)| query == "resolve_device_claims").cloned().unwrap();
        let (_, opening, told) = last(&calls);
        event(&mut workbench, Event::Answered { ticket: opening, result: Ok(json!({})) }, &mut host);
        event(&mut workbench, Event::Opened { instance: "mot_camera".into(), working_point: json!({}) }, &mut host);
        let (_, open, again) = last(&calls);
        assert_eq!(again, told, "told the same");
        assert!(open > opening, "asked again once the camera is open");
    }

    /// A device a node only reads (a camera watching the sequencer that triggers it) is its argument
    /// without a claim: whoever holds the device keeps it, the node is told what the device states of
    /// itself and again when that changes, and left unset it is simply not there.
    #[test]
    fn a_device_a_node_only_reads_is_never_claimed_and_tells_the_draft_its_facts() {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "watcher", "kind": "node", "label": "Watcher",
            "parameters": [{"name": "frames_per_cycle", "type": "int", "label": "Frames per cycle", "default": 1, "enabled_when": ["trigger_by_channel", [false]]},
                           {"name": "trigger_by_channel", "type": "bool", "label": "Trigger by channel", "default": true},
                           {"name": "trigger_channel", "type": "str", "label": "Trigger channel", "enabled_when": ["trigger_by_channel", [true]]}],
            "node": {"node_kind": "measurement", "outputs": [{"name": "frames"}], "queries": ["resolve_field_choices", "resolve_defaults"],
                     "devices": [{"capability": "camera.adapter", "argument": "camera", "protected_fields": []},
                                 {"capability": "sequencer.streamer", "argument": "trigger_source", "protected_fields": [], "reads_only": true,
                                  "enabled_when": ["trigger_by_channel", [true]]}]}}));
        let (_root, mut workbench, calls, mut host) = rig("reads-only", catalog);
        let lanes = |frames: Value| json!({"trigger_lanes": [{"lane": "ch11", "port": "emCCD", "label": "emCCD", "frames": frames}]});
        event(&mut workbench, Event::Opened { instance: "sequencer".into(), working_point: json!({"facts": lanes(Value::Null)}) }, &mut host);
        let node = apply(&mut workbench, &mut host, "add_node", json!({"type_id": "watcher"})).unwrap()["node"].as_str().unwrap().to_owned();
        event(&mut workbench, Event::Opened { instance: node_instance(&node), working_point: Value::Null }, &mut host);
        assert_eq!(workbench.node(&node).unwrap().draft.device_keys["trigger_source"], "sequencer", "the first open one, as any requirement's");
        let asked = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().rev().find(|(query, ..)| query == "resolve_field_choices").cloned().unwrap();
        let (_, first, args) = asked(&calls);
        assert_eq!(args["devices"]["trigger_source"]["facts"], lanes(Value::Null), "what the device states of itself reaches the draft");
        event(&mut workbench, Event::Answered { ticket: first, result: Ok(json!({})) }, &mut host);
        answer_asked(&mut workbench, &mut host, &calls, &node, "resolve_defaults", |_| Ok(json!({})));
        // The board now holds a pulse that triggers the lane three times a shot: the draft is asked again.
        event(&mut workbench, Event::Facts { instance: "sequencer".into(), facts: lanes(json!(3)) }, &mut host);
        let (_, second, args) = asked(&calls);
        assert!(second > first);
        assert_eq!(args["devices"]["trigger_source"]["facts"]["trigger_lanes"][0]["frames"], 3);
        event(&mut workbench, Event::Facts { instance: "sequencer".into(), facts: lanes(json!(3)) }, &mut host);
        assert_eq!(asked(&calls).1, second, "the same facts said again ask nothing");
        event(&mut workbench, Event::Answered { ticket: second, result: Ok(json!({})) }, &mut host);
        let defaults = calls.borrow().2.iter().rev().find(|(query, ..)| query == "resolve_defaults").cloned().unwrap();
        event(&mut workbench, Event::Answered { ticket: defaults.1, result: Ok(json!({})) }, &mut host);

        apply(&mut workbench, &mut host, "start_node", json!({"node": node})).unwrap();
        let prepared = calls.borrow().2.iter().rev().find(|(query, ..)| query == "prepare_run").cloned().unwrap();
        event(&mut workbench, Event::Answered { ticket: prepared.1, result: Ok(json!({"prepared": "p1"})) }, &mut host);
        let spec = calls.borrow().1.last().cloned().unwrap();
        assert_eq!((spec.devices["camera"].as_str(), spec.devices["trigger_source"].as_str()), ("mot_camera", "sequencer"));
        assert_eq!(spec.reads.iter().collect::<Vec<_>>(), ["trigger_source"], "read, and said so to the plugin host");
        assert!(workbench.device_claimant("sequencer").is_none(), "whoever plays the board is not kept from it");
        assert_eq!(workbench.device_claimant("mot_camera").as_deref(), Some("watcher"));
        apply(&mut workbench, &mut host, "stop_node", json!({"node": node})).unwrap();
        event(&mut workbench, Event::RunFinished { run: spec.run.clone(), outcome: "stopped".into(), error: None, generation: None }, &mut host);

        // Without the sequencer, the switch on asks for one; off, nothing of any sequencer is asked.
        event(&mut workbench, Event::Closed { instance: "sequencer".into(), error: None }, &mut host);
        let row = workbench.state(&host)["logic"][0].clone();
        assert!(row["issues"].to_string().contains("sequencer.streamer"), "{}", row["issues"]);
        // The device the switch turns on stands under the switch, with the channel; both are drawn while it is on.
        assert_eq!(row["form"]["device_gates"], json!({"trigger_source": "trigger_by_channel"}));
        assert!(row["form"]["controls"].as_array().unwrap().iter().all(|control| control.get("hidden").is_none()));
        // On, Frames per cycle stays, held: the switch decides it, it is not one of the switch's own rows.
        let frames = |row: &Value| row["form"]["controls"].as_array().unwrap().iter().find(|control| control["name"] == "frames_per_cycle").unwrap().clone();
        assert_eq!(frames(&row)["enabled"], false);
        apply(&mut workbench, &mut host, "edit_node", json!({"node": node, "values": {"trigger_by_channel": false}})).unwrap();
        let row = workbench.state(&host)["logic"][0].clone();
        let issues = row["issues"].to_string();
        assert!(!issues.contains("sequencer") && !issues.contains("trigger_source"), "{issues}");
        // Off, the switch's rows are not drawn: no device row is offered, the channel is hidden.
        assert!(row["form"]["device_choices"].get("trigger_source").is_none());
        let channel = row["form"]["controls"].as_array().unwrap().iter().find(|control| control["name"] == "trigger_channel").unwrap();
        assert_eq!(channel["hidden"], true);
        assert_eq!((frames(&row)["enabled"].clone(), frames(&row).get("hidden").cloned()), (json!(true), None));
        // On again, the field shows the count the node says the lane makes; the typed 1 stays in the draft.
        apply(&mut workbench, &mut host, "edit_node", json!({"node": node, "values": {"trigger_by_channel": true}})).unwrap();
        // The plugin says the count the lane makes only of a draft that triggers by channel.
        answer_asked(&mut workbench, &mut host, &calls, &node, "resolve_defaults",
            |facts| Ok(if facts["values"]["trigger_by_channel"] == true { json!({"frames_per_cycle": 3}) } else { json!({}) }));
        let row = workbench.state(&host)["logic"][0].clone();
        assert_eq!((frames(&row)["value"].clone(), frames(&row)["enabled"].clone()), (json!(3), json!(false)));
        assert_eq!(workbench.node(&node).unwrap().draft.values.get("frames_per_cycle").cloned().unwrap_or(json!(1)), json!(1));
    }

    /// A dataset input a switch enables (the waveguide calibration's ROI dataset): while the switch is on,
    /// its row stands under the switch and a Start without a chosen dataset is refused, saying so; off,
    /// nothing is asked for.
    #[test]
    fn an_input_a_switch_enables_must_be_chosen_while_it_is_on() {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "calibration", "kind": "node", "label": "Calibration",
            "parameters": [{"name": "roi_from_dataset", "type": "bool", "label": "ROI from an ROI dataset", "default": false}],
            "node": {"node_kind": "task", "inputs": [{"name": "roi", "delivery": "latest", "enabled_when": ["roi_from_dataset", [true]]}],
                     "outputs": [{"name": "frames"}],
                     "devices": [{"capability": "camera.adapter", "argument": "camera", "protected_fields": []}]}}));
        let (_root, mut workbench, _calls, mut host) = rig("switched-input", catalog);
        add_open_node(&mut workbench, &mut host, json!({"type_id": "calibration", "device_keys": {"camera": "mot_camera"}}));
        let issues = |workbench: &Workbench, host: &FakeHost| workbench.state(host)["logic"][0]["issues"].to_string();
        let picker = |workbench: &Workbench, host: &FakeHost| workbench.state(host)["logic"][0]["form"]["source_label"].clone();
        assert!(!issues(&workbench, &host).contains("must be selected"), "{}", issues(&workbench, &host));
        assert_eq!(picker(&workbench, &host), Value::Null, "off, no source row is drawn");
        apply(&mut workbench, &mut host, "edit_node", json!({"node": "calibration", "values": {"roi_from_dataset": true}})).unwrap();
        assert!(issues(&workbench, &host).contains("ROI must be selected"), "{}", issues(&workbench, &host));
        assert_eq!(picker(&workbench, &host), "ROI", "on, the source row asks for it");
        assert_eq!(workbench.state(&host)["logic"][0]["form"]["source_gate"], "roi_from_dataset", "and stands under the switch");
        apply(&mut workbench, &mut host, "edit_node", json!({"node": "calibration", "source_signal": "@logic/frames_panel/roi_frame"})).unwrap();
        assert!(!issues(&workbench, &host).contains("must be selected"), "{}", issues(&workbench, &host));
    }

    /// v2 _active_differs: a failed device and changed simulation settings are an Apply, not a Shut down.
    #[test]
    fn a_failed_device_and_changed_simulation_are_applied() {
        let (_root, mut workbench, calls, mut host) = rig("audit-apply", catalog());
        event(&mut workbench,Event::Failed { instance: "mot_camera".into(), error: "the plugin process exited".into() }, &mut host);
        assert_eq!(workbench.apparatus_state()["action"], "apply");
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(count(&calls, "open mot_camera camera.virtual_mot"), 2, "Apply opens it again");
        event(&mut workbench,Event::Opened { instance: "mot_camera".into(), working_point: json!({}) }, &mut host);
        assert_eq!(workbench.apparatus_state()["action"], "shut_down");
        apply(&mut workbench, &mut host, "edit_simulation", json!({"values": {"seed": 5}})).unwrap();
        assert_eq!(workbench.apparatus_state()["action"], "apply");
    }

    /// A device (and a node) whose plugin process was ended to release another device that did not
    /// answer opens again at once, as it stood open, and the Device Manager's line says why: no Apply.
    #[test]
    fn a_displaced_device_and_node_open_again_at_once() {
        let (_root, mut workbench, calls, mut host) = rig("audit-displaced", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        let why = "its plugin process was ended to release cam2, which did not answer; it opens again";
        event(&mut workbench, Event::Displaced { instance: "mot_camera".into(), error: why.into() }, &mut host);
        event(&mut workbench, Event::Displaced { instance: node_instance("camera_measurement"), error: why.into() }, &mut host);
        assert_eq!(count(&calls, "open mot_camera camera.virtual_mot"), 2, "opened again at once");
        assert_eq!(count(&calls, &format!("open {} camera_measurement", node_instance("camera_measurement"))), 2, "the node too");
        assert!(workbench.apparatus_state()["busy"].as_str().is_some_and(|busy| busy.starts_with("opening")), "{}", workbench.apparatus_state()["busy"]);
        event(&mut workbench, Event::Opened { instance: "mot_camera".into(), working_point: json!({}) }, &mut host);
        let report = workbench.apparatus_state()["report"].clone();
        assert!(report["text"].as_str().is_some_and(|text| text.contains("opened again: their plugin process was ended to release a device that did not answer")),
            "{report}");
        assert_eq!(report["severity"], "task");
        assert_eq!(workbench.apparatus_state()["action"], "shut_down", "nothing is left to apply");
    }

    fn device(workbench: &Workbench, id: &str) -> Value { workbench.device_rows().into_iter().find(|row| row["instance_id"] == id).unwrap() }

    fn lost(call: &str, error: &str) -> Event { Event::Disconnected { instance: "mot_camera".into(), call: call.into(), error: error.into() } }
    fn back(changed: &[&str]) -> Event { Event::Reconnected { instance: "mot_camera".into(), changed: changed.iter().map(|text| (*text).to_owned()).collect() } }

    /// An instrument that stops answering: its row says so and why, nothing starts on it, and nothing
    /// asks it anything by itself -- Apply neither.
    #[test]
    fn a_disconnected_device_says_so_and_nothing_starts_on_it_until_it_is_back() {
        let (_root, mut workbench, calls, mut host) = rig("link-lost", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 2, &mut host);
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "fields"), result: Ok(json!([
            {"field": {"name": "gain", "type": "float", "label": "Gain", "default": 0.0}, "current": 1.0, "live_write": true, "dependency_group": ["gain"]}])) }, &mut host);
        let why = "OSError: the handle is dead";
        event(&mut workbench, lost("values", why), &mut host);
        let row = device(&workbench, "mot_camera");
        assert_eq!((&row["state"], &row["error"], &row["publishable"]), (&json!("disconnected"), &json!(why), &json!(false)));
        let field = &row["fields"][0];
        assert_eq!((&field["current"], &field["editable"], &field["form"]["status"]), (&json!(1.0), &json!(false), &json!("Disconnected")), "what was read stays, locked");
        assert_eq!(workbench.apparatus_state()["report"], json!({"text": format!("mot_camera disconnected: {why}"), "severity": "error"}));
        assert!(workbench.device_log("mot_camera", 1)[0].contains("disconnected at values: OSError: the handle is dead"), "{:?}", workbench.device_log("mot_camera", 1));
        assert_eq!(device(&workbench, "sequencer")["state"], "open");
        let refused = apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap_err();
        assert!(refused.contains(&format!("mot_camera is disconnected ({why}); Reconnect it")), "{refused}");
        assert!(apply(&mut workbench, &mut host, "publish_device", json!({"device": "mot_camera", "published": true})).unwrap_err().contains("disconnected"));
        assert_eq!((count(&calls, "close mot_camera"), &workbench.apparatus_state()["action"]), (0, &json!("shut_down")), "it stays as it is, and Apply has nothing to do for it");

        // Back: open, nothing left to say, and it can be used at once.
        event(&mut workbench, back(&[]), &mut host);
        let row = device(&workbench, "mot_camera");
        assert_eq!((&row["state"], &row["error"], &row["fields"][0]["editable"]), (&json!("open"), &Value::Null, &json!(true)));
        assert_eq!(workbench.apparatus_state()["report"], json!({"text": "mot_camera connected again", "severity": "task"}));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        assert_eq!(calls.borrow().1.len(), 1);
    }

    /// Reconnect: one device, on the operator's word, while nothing uses it; the row says what came of it.
    #[test]
    fn reconnect_touches_one_device_and_says_which_settings_it_has_not_kept() {
        let (_root, mut workbench, calls, mut host) = rig("link-back", catalog());
        let reconnects = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().filter(|(name, ..)| name == "reconnect").count();
        let mut request = 40;
        let mut ask = |workbench: &mut Workbench, host: &mut FakeHost| { request += 1; workbench.apply("reconnect_device", &json!({"device": "mot_camera"}), &Origin::Operator, request, host); request };
        let answer = |workbench: &mut Workbench, request: u64| workbench.take_replies().into_iter().find(|(id, _)| *id == request).map(|(_, reply)| reply).expect("an answer");
        let refused = ask(&mut workbench, &mut host);
        assert_eq!(answer(&mut workbench, refused).unwrap_err(), "mot_camera is not disconnected");

        // Device Control is open on it; the row's own edit waits for Apply.
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 2, &mut host);
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "fields"), result: Ok(json!([])) }, &mut host);
        apply(&mut workbench, &mut host, "edit_device", json!({"device": "mot_camera", "parameters": {"exposure_seconds": 0.05}})).unwrap();
        event(&mut workbench, lost("tune gain", "OSError: dead"), &mut host);
        let request = ask(&mut workbench, &mut host);
        assert_eq!((reconnects(&calls), &device(&workbench, "mot_camera")["reconnecting"]), (1, &json!(true)));
        let twice = ask(&mut workbench, &mut host);
        assert_eq!((answer(&mut workbench, twice).unwrap_err().as_str(), reconnects(&calls)), ("mot_camera is reconnecting", 1));

        // It did not open: still disconnected, with the new reason.
        event(&mut workbench, lost("reconnect", "OSError: no such device"), &mut host);
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "reconnect"), result: Err("OSError: no such device".into()) }, &mut host);
        assert_eq!(answer(&mut workbench, request).unwrap_err(), "mot_camera did not reconnect: OSError: no such device");
        let row = device(&workbench, "mot_camera");
        assert_eq!((&row["state"], &row["error"], &row["reconnecting"]), (&json!("disconnected"), &json!("OSError: no such device"), &json!(false)));
        assert_eq!(workbench.apparatus_state()["report"], json!({"text": "mot_camera did not reconnect: OSError: no such device", "severity": "error"}));

        // It opened, not as it was: said, and Device Control shows it as it is now.
        let before = calls.borrow().2.iter().filter(|(name, ..)| name == "fields").count();
        let request = ask(&mut workbench, &mut host);
        event(&mut workbench, back(&["Exposure 0.02 s -> 0.01 s"]), &mut host);
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "reconnect"), result: Ok(json!({})) }, &mut host);
        assert_eq!(answer(&mut workbench, request).unwrap(), json!({"device": "mot_camera"}));
        let row = device(&workbench, "mot_camera");
        assert_eq!((&row["state"], &row["pending"], &row["reconnecting"]), (&json!("open"), &json!("change"), &json!(false)));
        assert_eq!(workbench.apparatus_state()["report"], json!({"text": "mot_camera connected again, with other settings: Exposure 0.02 s -> 0.01 s", "severity": "warning"}));
        assert_eq!(calls.borrow().2.iter().filter(|(name, ..)| name == "fields").count(), before + 1);
        assert_eq!((count(&calls, "close mot_camera"), count(&calls, "open mot_camera camera.virtual_mot")), (0, 1));

        // Not under a run that has not ended yet; and here, where its cable is, though another computer uses it.
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        event(&mut workbench, lost("arm", "OSError: dead"), &mut host);
        let refused = ask(&mut workbench, &mut host);
        assert_eq!(answer(&mut workbench, refused).unwrap_err(), "mot_camera: not reconnected -- device is in use by camera_measurement");
        event(&mut workbench, Event::RunFinished { run: "camera_measurement#1".into(), outcome: "failed".into(), error: None, generation: None }, &mut host);
        workbench.devices.get_mut("mot_camera").unwrap().published = true;
        ask(&mut workbench, &mut host);
        assert_eq!(reconnects(&calls), 3);
    }

    /// Only the operator's reading asks the instrument for everything, however long that takes; where one of
    /// the program's own took its place meanwhile, it is answered with what that brings, or by its own error.
    #[test]
    fn a_reading_nobody_asked_for_says_so() {
        let (_root, mut workbench, calls, mut host) = rig("unasked-reading", catalog());
        let last = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().rev().find(|(name, ..)| name == "fields").cloned().unwrap();
        let rows = |value: f64| json!([{"field": {"name": "gain", "type": "float", "label": "Gain", "default": 0.0, "unit": "dB"}, "current": value,
            "live_write": true, "dependency_group": ["gain"]}]);
        workbench.apply("read_device", &json!({"device": "mot_camera", "unasked": true}), &Origin::Operator, 2, &mut host);
        assert_eq!(last(&calls).2, json!({"units": {}, "unasked": true}), "a window's own");
        event(&mut workbench, Event::Answered { ticket: last(&calls).1, result: Ok(rows(1.0)) }, &mut host);
        workbench.take_replies();

        // Refresh, and a tune answered while it is under way: the reading after the tune comes last.
        for answered in [Ok(rows(2.0)), Err("the instrument did not answer".to_owned())] {
            workbench.apply("tune_device", &json!({"device": "mot_camera", "field": "gain", "value": 2.0}), &Origin::Operator, 3, &mut host);
            workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 4, &mut host);
            let refresh = last(&calls);
            assert_eq!(refresh.2, json!({"units": {}}), "the operator's");
            event(&mut workbench, Event::Answered { ticket: asked(&calls, "tune"), result: Ok(json!(2.0)) }, &mut host);
            event(&mut workbench, Event::Answered { ticket: refresh.1, result: answered.clone() }, &mut host);
            event(&mut workbench, Event::Answered { ticket: last(&calls).1, result: Ok(rows(2.0)) }, &mut host);
            let said: Vec<_> = workbench.take_replies().into_iter().map(|(request, reply)| (request, reply.map(|reply| reply["fields"][0]["current"].clone()))).collect();
            assert_eq!(said, [(3, Ok(Value::Null)), (4, answered.map(|_| json!(2.0)))]);
        }
        // Another of the operator's takes its place: that one is answered.
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 5, &mut host);
        let first = last(&calls).1;
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 6, &mut host);
        event(&mut workbench, Event::Answered { ticket: first, result: Ok(rows(1.0)) }, &mut host);
        event(&mut workbench, Event::Answered { ticket: last(&calls).1, result: Ok(rows(3.0)) }, &mut host);
        let said: Vec<_> = workbench.take_replies().into_iter().map(|(request, reply)| (request, reply.is_ok())).collect();
        assert_eq!(said, [(5, false), (6, true)]);
    }

    /// What a tune read back stands in its row at once, in the unit the row is read in; the rest is shown
    /// from what the device last said: its instrument is not read whole again.
    #[test]
    fn a_tune_and_another_unit_ask_the_instrument_nothing_more() {
        let (_root, mut workbench, calls, mut host) = rig("tune-reread", catalog());
        let last = |calls: &Rc<RefCell<Calls>>, op: &str| calls.borrow().2.iter().rev().find(|(name, ..)| name == op).cloned().unwrap();
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 2, &mut host);
        let (_, ticket, params) = last(&calls, "fields");
        assert_eq!(params, json!({"units": {}}), "the operator's reading asks the instrument");
        event(&mut workbench, Event::Answered { ticket, result: Ok(json!([
            {"field": {"name": "gain", "type": "float", "label": "Gain", "default": 0.0, "unit": "dB"}, "current": 1.0, "live_write": true, "dependency_group": ["gain"]}])) }, &mut host);
        let tune = |workbench: &mut Workbench, host: &mut FakeHost, asked: Value, readback: f64| {
            workbench.apply("tune_device", &asked, &Origin::Operator, 3, host);
            event(workbench, Event::Answered { ticket: last(&calls, "tune").1, result: Ok(json!(readback)) }, host);
            let row = workbench.device_rows().into_iter().find(|row| row["instance_id"] == "mot_camera").unwrap();
            row["fields"][0]["form"]["current_text"].clone()
        };
        assert_eq!(tune(&mut workbench, &mut host, json!({"device": "mot_camera", "field": "gain", "value": 2.0}), 2.5), "2.5 dB");
        assert_eq!(last(&calls, "fields").2, json!({"units": {}, "reread": false}));
        assert_eq!(tune(&mut workbench, &mut host, json!({"device": "mot_camera", "field": "gain", "value": 3.0, "unit": "dB"}), 3.5), "3.5 dB");
        assert_eq!(tune(&mut workbench, &mut host, json!({"device": "mot_camera", "field": "gain", "value": 400.0, "unit": "cB"}), 400.0), "3.5 dB",
            "a number in another unit than the row's waits for the reading");
        workbench.apply("read_device", &json!({"device": "mot_camera", "units": {"gain": "dB"}, "reread": false}), &Origin::Operator, 4, &mut host);
        assert_eq!(last(&calls, "fields").2, json!({"units": {"gain": "dB"}, "reread": false}));
    }

    #[test]
    fn simulation_rules_come_from_the_plugin_and_missing_declarations_preserve_saved_values() {
        let (_root, mut workbench, _calls, mut host) = rig("simulation-schema-owner", catalog());
        let refusal=apply(&mut workbench,&mut host,"edit_simulation",json!({"values":{"seed":-1}})).unwrap_err();
        assert!(refusal.contains("at least 0"),"{refusal}");
        let mut declared=catalog();
        declared["configuration_schemas"]["simulation"]=json!([
            {"name":"plugin_setting","type":"int","label":"Plugin setting","default":12,"minimum":10}
        ]);
        let (_root, mut workbench, _calls, mut host)=rig("simulation-other-owner",declared);
        apply(&mut workbench,&mut host,"edit_simulation",json!({"values":{"plugin_setting":15}})).unwrap();
        assert_eq!(workbench.apparatus.simulation["plugin_setting"],15);
        assert!(apply(&mut workbench,&mut host,"edit_simulation",json!({"values":{"seed":2}})).is_err());

        let mut missing=catalog(); missing.as_object_mut().unwrap().remove("configuration_schemas");
        let root=scratch("simulation-unavailable-owner");
        std::fs::write(root.join("apparatus.json"),RIG.replace("\"simulation\": {}","\"simulation\": {\"seed\":7,\"unknown_owner_value\":\"keep\"}")).unwrap();
        let mut workbench=Workbench::new(&root,Box::new(FakePlugins{calls:Rc::default(),catalog:missing})).unwrap();
        let mut host=FakeHost::default();
        assert_eq!(workbench.apparatus.simulation["seed"],7,"saved configuration survives unavailable plugin declarations");
        assert_eq!(workbench.apparatus.simulation["unknown_owner_value"],"keep");
        assert!(apply(&mut workbench,&mut host,"edit_simulation",json!({"values":{"seed":2}})).unwrap_err().contains("declares"));
    }

    /// v2 _path_unread: a file not read in full is never replaced by Save unless asked; the draft is not that file.
    #[test]
    fn an_apparatus_not_read_in_full_is_not_written_back_smaller() {
        let root = scratch("audit-unread");
        let path = root.join("apparatus.json");
        std::fs::write(&path, r#"{"format": "zlc.installation", "simulation": {},
          "devices": [{"instance_id": "a", "role": "cam", "type_id": "camera.virtual_mot", "parameters": {"exposure_seconds": 0.02, "gone": 1}},
                      {"instance_id": "b", "role": "cam", "type_id": "camera.virtual_mot", "parameters": {}}]}"#).unwrap();
        let (mut bench, _calls) = workbench(&root);
        let mut host = FakeHost::default();
        let state = bench.apparatus_state();
        assert_eq!((state["dirty"].as_bool(), state["unread"].as_str()), (Some(true), Some("2 of its devices or settings were left out")));
        let refused = apply(&mut bench, &mut host, "save_apparatus", json!({"path": path.display().to_string()})).unwrap_err();
        assert!(refused.starts_with("apparatus.json was not read in full"), "{refused}");
        assert!(std::fs::read_to_string(&path).unwrap().contains("\"b\""), "the file keeps what the draft left out");
        apply(&mut bench, &mut host, "save_apparatus", json!({"path": path.display().to_string(), "replace_unread": true})).unwrap();
        assert_eq!(bench.apparatus_state()["dirty"], false);
        // A file that cannot be read at all: the draft is empty and not that file.
        std::fs::write(&path, "{ \"format\": ").unwrap();
        let (mut unread, _calls) = workbench(&root);
        assert!(unread.apparatus_state()["unread"].as_str().unwrap().starts_with("it could not be read"));
        apply(&mut unread, &mut host, "add_device", json!({"type_id": "camera.virtual_mot"})).unwrap();
        assert!(apply(&mut unread, &mut host, "save_apparatus", json!({"path": path.display().to_string()})).is_err());
        apply(&mut unread, &mut host, "save_apparatus", json!({"path": root.join("other.json").display().to_string()})).unwrap();
    }

    /// v2 DeviceUseCoordinator: one record of who uses a device; Apply, Close, Remote and a driving
    /// command are refused while the Pulse Editor drives it, in v2's words.
    #[test]
    fn a_device_an_outside_driver_holds_is_not_changed_published_or_driven() {
        let (_root, mut workbench, calls, mut host) = rig("audit-outside", catalog());
        workbench.device_users().lock().unwrap().insert("sequencer".into(), "PulseGUI".into());
        workbench.device_users().lock().unwrap().insert("mot_camera".into(), "PulseGUI".into());
        assert_eq!(apply(&mut workbench, &mut host, "publish_device", json!({"device": "sequencer", "published": true})).unwrap_err(),
                   "sequencer: not published -- device is in use by PulseGUI");
        apply(&mut workbench, &mut host, "edit_device", json!({"device": "mot_camera", "parameters": {"exposure_seconds": 0.07}})).unwrap();
        assert_eq!(apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap_err(), "device changes did not apply: device is in use by PulseGUI");
        assert_eq!(apply(&mut workbench, &mut host, "close_device", json!({"device": "sequencer"})).unwrap_err(),
                   "device changes did not apply: device is in use by PulseGUI");
        assert_eq!(apply(&mut workbench, &mut host, "device_command", json!({"device": "mot_camera", "command": "editor_send"})).unwrap_err(), "device is in use by PulseGUI");
        assert!(!calls.borrow().0.iter().any(|call| call.starts_with("close") || call.starts_with("publish")), "{:?}", calls.borrow().0);
    }

    /// v2 broker: one physical instrument binds one row; the later row naming it is refused before it opens.
    #[test]
    fn one_instrument_binds_one_row() {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "rf.visa", "kind": "device", "family": "rf", "label": "VISA RF",
            "capabilities": ["rf.source"], "identity": "visa:{resource}", "parameters": [{"name": "resource", "type": "str", "label": "Resource", "default": ""}]}));
        let root = scratch("audit-identity");
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        for (id, resource) in [("rf", "TCPIP::10.0.0.5::INSTR"), ("rf2", "tcpip::10.0.0.5::instr"), ("rf3", "TCPIP::10.0.0.6::INSTR")] {
            apply(&mut workbench, &mut host, "add_device", json!({"type_id": "rf.visa", "instance_id": id, "parameters": {"resource": resource}})).unwrap();
        }
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        let rows = workbench.device_rows();
        assert_eq!(rows.iter().map(|row| row["state"].as_str().unwrap()).collect::<Vec<_>>(), ["opening", "failed", "opening"]);
        assert_eq!(rows[1]["error"], "RuntimeError: physical device 'visa:tcpip::10.0.0.5::instr' is already bound (to rf)");
        assert_eq!(count(&calls, "open rf2 rf.visa"), 0, "refused before it is opened");
    }

    /// An IMU on the serial port its row names (it scans for one), and a board whose UART Init
    /// finds when its row leaves it blank: both bind their port.
    fn ports_catalog() -> Value {
        let mut catalog = catalog();
        let types = catalog["types"].as_array_mut().unwrap();
        types.push(json!({"type_id": "waveform.n100", "kind": "device", "family": "waveform", "label": "IMU", "resources": ["serial:{port}"], "queries": ["discover", "resolve"],
            "parameters": [{"name": "port", "type": "str", "label": "Serial port", "default": "", "blank_label": "found on Init"}]}));
        types.push(json!({"type_id": "sequencer.local", "kind": "device", "family": "sequencer", "label": "Board", "resources": ["serial:{uart_port}"], "queries": ["resolve"],
            "parameters": [{"name": "backend", "type": "str", "label": "Board transport", "default": "auto"},
                           {"name": "uart_port", "type": "str", "label": "UART port", "default": "", "blank_label": "found on Init"}]}));
        catalog
    }

    /// A draft of these rows (id, type, settings), not applied.
    fn ports_rig(name: &str, rows: &[(&str, &str, Value)]) -> (Workbench, Rc<RefCell<Calls>>, FakeHost) {
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&scratch(name), Box::new(FakePlugins { calls: calls.clone(), catalog: ports_catalog() })).unwrap();
        let mut host = FakeHost::default();
        for (id, type_id, parameters) in rows {
            apply(&mut workbench, &mut host, "add_device", json!({"type_id": type_id, "instance_id": id, "parameters": parameters})).unwrap();
        }
        (workbench, calls, host)
    }

    /// Every resolve asked so far: (ticket, {instance, parameters, excluded}).
    fn resolves(calls: &Rc<RefCell<Calls>>) -> Vec<(u64, Value)> {
        calls.borrow().2.iter().filter(|(op, ..)| op == "resolve").map(|(_, ticket, params)| (*ticket, params.clone())).collect()
    }

    /// Init finds what a row leaves blank before the row opens, while the other rows open at once: a
    /// board's UART among the ports nothing binds, pinned into the apparatus, which then reads unsaved.
    #[test]
    fn init_finds_a_blank_port_on_the_free_ports_and_pins_it() {
        let (mut wb, calls, mut host) = ports_rig("resolve", &[("sequencer", "sequencer.local", json!({})), ("n100", "waveform.n100", json!({"port": "com3"}))]);
        apply(&mut wb, &mut host, "save_apparatus", json!({"path": "apparatus.json"})).unwrap();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(count(&calls, "open n100 waveform.n100"), 1, "the IMU opens at once");
        assert_eq!(count(&calls, "open sequencer sequencer.local"), 0, "the board waits to be found");
        let asked = resolves(&calls);
        assert_eq!((asked.len(), &asked[0].1["instance"], &asked[0].1["excluded"]), (1, &json!("sequencer"), &json!(["serial:COM3"])));
        let state = wb.apparatus_state();
        assert_eq!((state["busy"].as_str(), state["dirty"].as_bool()), (Some("initializing devices · finding sequencer's UART port"), Some(false)));
        assert_eq!((wb.device_rows()[0]["state"].as_str(), wb.device_rows()[0]["resolving"].as_bool()), (Some("opening"), Some(true)));
        event(&mut wb, Event::Answered { ticket: asked[0].0, result: Ok(json!({"found": {"uart_port": "COM5"},
            "note": "board UART found on COM5 (passed over COM3: bound)"})) }, &mut host);
        assert_eq!(count(&calls, "open sequencer sequencer.local"), 1, "opened with what was found");
        assert_eq!(wb.apparatus.draft[0].parameters["uart_port"], "COM5");
        assert_eq!(wb.apparatus_state()["dirty"], true, "pinned into the apparatus, not saved");
        assert_eq!(wb.device_rows()[0]["pending"], Value::Null, "what opened is what the apparatus says");
        for device in ["n100", "sequencer"] { event(&mut wb, Event::Opened { instance: device.into(), working_point: json!({}) }, &mut host); }
        assert_eq!(wb.apparatus_state()["report"]["text"], "2 devices initialized: sequencer, n100 · sequencer: board UART found on COM5 \
                   (passed over COM3: bound), written into the apparatus -- Save to keep it");
    }

    /// One port, one row: of rows binding one resource the later is refused before it opens, however it spells it.
    #[test]
    fn two_rows_binding_one_port_open_only_the_first() {
        let (mut wb, calls, mut host) = ports_rig("bound", &[("n100", "waveform.n100", json!({"port": "COM3"})),
            ("n100b", "waveform.n100", json!({"port": r"\\.\com3"})), ("sequencer", "sequencer.local", json!({"uart_port": " COM3"}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        let rows = wb.device_rows();
        assert_eq!(rows.iter().map(|row| row["state"].as_str().unwrap()).collect::<Vec<_>>(), ["opening", "failed", "failed"]);
        for row in &rows[1..] { assert_eq!(row["error"], "RuntimeError: serial:COM3 is already bound (to n100)"); }
        assert_eq!((count(&calls, "open n100b waveform.n100"), count(&calls, "open sequencer sequencer.local"), resolves(&calls).len()), (0, 0, 0));
    }

    /// A scan is handed what the apparatus binds, touches none of it, and says what it passed over.
    #[test]
    fn a_scan_passes_over_the_bound_ports() {
        let (mut wb, calls, mut host) = ports_rig("scan-bound", &[("n100", "waveform.n100", json!({"port": "COM3"}))]);
        wb.apply("discover_devices", &json!({}), &Origin::Operator, 7, &mut host);
        let (_, ticket, asked) = calls.borrow().2.iter().find(|(op, ..)| op == "discover").cloned().unwrap();
        assert_eq!(asked, json!({"type_id": "waveform.n100", "excluded": ["serial:COM3"]}));
        event(&mut wb, Event::Answered { ticket, result: Ok(json!({"found": [], "notes": []})) }, &mut host);
        assert_eq!(wb.take_replies().pop().unwrap().1.unwrap()["message"], "discovered 0 devices; camera: No module named pypylon · passed over COM3 (n100)");
    }

    /// A row whose blank port is not found fails with what its resolve tried; the others open as ever,
    /// and Apply looks for it again.
    #[test]
    fn a_resolve_that_finds_nothing_fails_only_its_row() {
        let (mut wb, calls, mut host) = ports_rig("resolve-error", &[("sequencer", "sequencer.local", json!({"backend": "uart"})), ("n100", "waveform.n100", json!({"port": "COM3"}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        let why = "no board UART on the free ports (tried COM4: timeout; passed over COM3: bound)";
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[0].0, result: Err(why.into()) }, &mut host);
        event(&mut wb, Event::Opened { instance: "n100".into(), working_point: json!({}) }, &mut host);
        let rows = wb.device_rows();
        assert_eq!((rows[0]["state"].as_str(), rows[0]["error"].as_str(), rows[1]["state"].as_str()), (Some("failed"), Some(why), Some("open")));
        assert_eq!(count(&calls, "open sequencer sequencer.local"), 0);
        let state = wb.apparatus_state();
        assert_eq!(state["report"]["text"], format!("1 device initialized: n100 · 1 failed -- sequencer: {why}"));
        assert_eq!((state["action"].as_str(), wb.apparatus.draft[0].parameters["uart_port"].as_str()), (Some("apply"), Some("")));
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(resolves(&calls).len(), 2, "Apply looks again");
    }

    /// The system's words for a serial open that failed: the port is not there, is open in another program, is stuck.
    const ABSENT: &str = "The system cannot find the file specified. (os error 2)";
    const HELD: &str = "Access is denied. (os error 5)";
    const STUCK: &str = "Incorrect function. (os error 1)";

    /// A row's open that failed on its own serial port: the failure as the shared serial open says it
    /// (zlc_pulse::serial::OpenFailure, zlc_atom.devices.SerialPortError).
    fn could_not(port: &str, words: &str) -> String { format!("SerialPortError: {port} could not be opened: {words} -- serial ports on this PC: COM5 (USB-SERIAL CH340)") }

    /// A serial port that would not open, as it is told beside the outcome that met it.
    fn fault(port: &str, words: &str) -> crate::SerialFault { crate::SerialFault { port: port.into(), error: words.into() } }

    /// Row `id`'s open failing on its own `port`, which would not open.
    fn unopened(id: &str, port: &str, words: &str) -> Event {
        Event::met_serial_faults(id, vec![fault(port, words)], Event::Failed { instance: id.into(), error: could_not(port, words) })
    }

    /// Types whose resources share a kind scan one after another (each opens every free port of its
    /// kind at once); a type of another kind and one that binds nothing scan beside them. A type that
    /// misses its deadline frees its kind for the next, and the reply waits for every type, said in
    /// the catalogue's order.
    #[test]
    fn a_scan_asks_types_of_one_resource_kind_one_after_another() {
        let mut catalog = ports_catalog();
        let types = catalog["types"].as_array_mut().unwrap();
        types[0]["queries"] = json!(["discover"]);
        types.push(json!({"type_id": "waveform.hwt", "kind": "device", "family": "waveform", "label": "Magnetometer", "resources": ["serial:{port}"],
            "queries": ["discover"], "parameters": [{"name": "port", "type": "str", "label": "Serial port", "default": ""}]}));
        types.push(json!({"type_id": "rf.scope", "kind": "device", "family": "rf", "label": "Scope", "resources": ["visa:{resource}"],
            "queries": ["discover"], "parameters": [{"name": "resource", "type": "str", "label": "VISA resource", "default": ""}]}));
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut wb = Workbench::new(&scratch("scan-kinds"), Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        let asked = |calls: &Rc<RefCell<Calls>>| -> Vec<(u64, String)> { calls.borrow().0.iter().filter_map(|call| {
            let mut parts = call.split(' ');
            (parts.next()? == "discover").then_some(())?;
            Some((parts.next()?.parse().ok()?, parts.next()?.to_owned()))
        }).collect() };
        let ticket = |calls: &Rc<RefCell<Calls>>, type_id: &str| asked(calls).iter().find(|(_, asked)| asked == type_id).unwrap().0;
        let names = |calls: &Rc<RefCell<Calls>>| asked(calls).into_iter().map(|(_, type_id)| type_id).collect::<Vec<_>>();
        wb.apply("discover_devices", &json!({}), &Origin::Operator, 7, &mut host);
        assert_eq!(names(&calls), ["camera.virtual_mot", "waveform.n100", "rf.scope"], "the second serial type waits; the others scan beside");
        event(&mut wb, Event::Answered { ticket: ticket(&calls, "rf.scope"), result: Ok(json!({"found": [], "notes": []})) }, &mut host);
        event(&mut wb, Event::Answered { ticket: ticket(&calls, "camera.virtual_mot"), result: Ok(json!({"found": [], "notes": []})) }, &mut host);
        assert_eq!(names(&calls).len(), 3, "the serial kind is still taken");
        event(&mut wb, Event::Answered { ticket: ticket(&calls, "waveform.n100"), result: Ok(json!({"found": [{"instance_id": "n100_COM5", "parameters": {"port": "COM5"}}], "notes": []})) }, &mut host);
        assert_eq!(names(&calls), ["camera.virtual_mot", "waveform.n100", "rf.scope", "waveform.hwt"], "asked once the one before it answered");
        assert!(wb.take_replies().is_empty(), "the reply waits for every type");
        assert_eq!(apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap_err(), "hardware scan still running: waveform.hwt");
        event(&mut wb, Event::Answered { ticket: ticket(&calls, "waveform.hwt"), result: Err("no answer within 20s".into()) }, &mut host);
        let (request, reply) = wb.take_replies().pop().unwrap();
        assert_eq!((request, reply.unwrap()["message"].as_str().map(str::to_owned)),
                   (7, Some("discovered 1 device; waveform.hwt: no answer within 20s; camera: No module named pypylon".to_owned())));
        assert_eq!(wb.apparatus_state()["discovered"][0]["parameters"]["port"], "COM5");
    }

    /// A filled-in port is a record of an earlier find: a row whose port would not open is looked for
    /// again with its type's resolve (without that port), found elsewhere, pinned and opened there,
    /// and the Init line and the row's own log say what happened, in the words it failed with.
    #[test]
    fn a_named_port_that_is_gone_is_looked_for_again_and_found_elsewhere() {
        let (mut wb, calls, mut host) = ports_rig("stale", &[("n100", "waveform.n100", json!({"port": "COM3"}))]);
        apply(&mut wb, &mut host, "save_apparatus", json!({"path": "apparatus.json"})).unwrap();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!((count(&calls, "open n100 waveform.n100"), resolves(&calls).len()), (1, 0), "a named port opens at once");
        event(&mut wb, unopened("n100", "COM3", ABSENT), &mut host);
        let gone = could_not("COM3", ABSENT);
        let asked = resolves(&calls);
        assert_eq!((asked.len(), &asked[0].1["parameters"]["port"]), (1, &json!("")), "looked for without the port it named");
        assert_eq!((wb.device_rows()[0]["state"].as_str(), wb.device_rows()[0]["resolving"].as_bool()), (Some("opening"), Some(true)));
        assert_eq!(wb.apparatus_state()["busy"], "initializing devices · finding n100's serial port");
        let log = wb.device_log("n100", 10);
        assert!(log[0].ends_with(&format!("] open failed: {gone}")) && log[1].ends_with("] looking for it again on the serial ports there are"), "{log:?}");
        event(&mut wb, Event::Answered { ticket: asked[0].0, result: Ok(json!({"found": {"port": "COM5"}, "note": "N100 streaming on COM5"})) }, &mut host);
        assert_eq!((count(&calls, "open n100 waveform.n100"), wb.apparatus.draft[0].parameters["port"].as_str()), (2, Some("COM5")));
        assert_eq!(wb.apparatus_state()["dirty"], true, "pinned into the apparatus, not saved");
        event(&mut wb, Event::Opened { instance: "n100".into(), working_point: json!({}) }, &mut host);
        let found = format!("{gone}; looked again: N100 streaming on COM5, written into the apparatus -- Save to keep it");
        assert_eq!(wb.apparatus_state()["report"]["text"], format!("1 device initialized: n100 · n100: {found}"));
        assert!(wb.device_log("n100", 10)[2].ends_with(&format!("] found: {found}")));
        assert_eq!(wb.device_rows()[0]["unopened_ports"], json!([]), "it has its port");
    }

    /// Whatever kept its port from opening, a row is looked for again, and not found it fails with both
    /// failures; the open of what a resolve found is not looked for once more, nor is a row that failed
    /// with its port open. Every failure is in the device's own log.
    #[test]
    fn a_port_looked_for_again_fails_once_with_both_reasons() {
        let (mut wb, calls, mut host) = ports_rig("stale-error", &[("n100", "waveform.n100", json!({"port": "COM3"})),
            ("imu", "waveform.n100", json!({"port": "COM7"})), ("board", "sequencer.local", json!({"uart_port": "COM10"}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut wb, unopened("n100", "COM3", HELD), &mut host);
        let nothing = "RuntimeError: no WHEELTEC N100 streams on the free serial ports (listened to COM5)";
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[0].0, result: Err(nothing.into()) }, &mut host);
        let silent = "RuntimeError: no packets on COM7";
        event(&mut wb, Event::Failed { instance: "imu".into(), error: silent.into() }, &mut host);
        assert_eq!(resolves(&calls).len(), 1, "its port opened: nothing to look for");
        // The board's COM10 is stuck: found again on COM4, whose open then fails the same way -- once.
        event(&mut wb, unopened("board", "COM10", STUCK), &mut host);
        assert_eq!(resolves(&calls)[1].1["parameters"]["uart_port"], "");
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[1].0, result: Ok(json!({"found": {"uart_port": "COM4"}, "note": "board UART found on COM4"})) }, &mut host);
        event(&mut wb, unopened("board", "COM4", STUCK), &mut host);
        assert_eq!(resolves(&calls).len(), 2, "what a resolve found is not looked for again");
        let (both, again) = (format!("{}; looked again: {nothing}", could_not("COM3", HELD)), could_not("COM4", STUCK));
        let rows = wb.device_rows();
        assert_eq!(rows.iter().map(|row| row["state"].as_str().unwrap()).collect::<Vec<_>>(), ["failed", "failed", "failed"]);
        assert_eq!((rows[0]["error"].as_str(), rows[1]["error"].as_str(), rows[2]["error"].as_str()), (Some(both.as_str()), Some(silent), Some(again.as_str())));
        assert!(wb.device_log("n100", 10).last().unwrap().ends_with(&format!("] not found: {both}")));
        assert!(wb.device_log("imu", 10).last().unwrap().ends_with(&format!("] open failed: {silent}")));
        assert!(wb.device_log("board", 10).last().unwrap().ends_with(&format!("] open failed: {again}")));
    }

    /// The local board on Auto that came up over JTAG says so on the Init line, from its open: after
    /// Init found no UART for it, the row stays as it was (nothing found to pin), it opens without a
    /// port, and its log says it was not found and what each port came to.
    #[test]
    fn an_open_says_its_note_on_the_init_line() {
        let (mut wb, calls, mut host) = ports_rig("open-note", &[("sequencer", "sequencer.local", json!({}))]);
        apply(&mut wb, &mut host, "save_apparatus", json!({"path": "apparatus.json"})).unwrap();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        let tried = "no board UART on the free ports (tried COM4: opened, no matching board: UART reply timed out)";
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[0].0, result: Ok(json!({"found": {}, "note": tried})) }, &mut host);
        assert_eq!((count(&calls, "open sequencer sequencer.local"), wb.apparatus_state()["dirty"].as_bool()), (1, Some(false)), "nothing to write");
        assert!(wb.device_log("sequencer", 10).last().unwrap().ends_with(&format!("] not found: {tried}")));
        event(&mut wb, Event::Opened { instance: "sequencer".into(), working_point: json!({"note": "opened over JTAG-to-AXI under Auto, not its UART"}) }, &mut host);
        assert_eq!(wb.apparatus_state()["report"]["text"],
                   format!("1 device initialized: sequencer · sequencer: {tried} · sequencer: opened over JTAG-to-AXI under Auto, not its UART"));
    }

    /// The lab's case: the board's COM10 would not open and is looked for again; nothing answers, so the
    /// row fails with both reasons -- it names a UART, and no other way to the board is taken for it --
    /// and keeps COM10, for the next Init or Apply to open first. A search that finds nothing never
    /// writes the row, and nothing reads as changed.
    #[test]
    fn a_search_that_finds_nothing_keeps_the_rows_port() {
        let (mut wb, calls, mut host) = ports_rig("keep-port", &[("board", "sequencer.local", json!({"uart_port": "COM10"}))]);
        apply(&mut wb, &mut host, "save_apparatus", json!({"path": "apparatus.json"})).unwrap();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut wb, unopened("board", "COM10", STUCK), &mut host);
        assert_eq!(resolves(&calls)[0].1["parameters"]["uart_port"], "", "looked for without the port it named");
        let tried = "no board UART on the free ports (tried COM13: opened, no matching board: UART reply timed out)";
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[0].0, result: Ok(json!({"found": {}, "note": tried})) }, &mut host);
        assert_eq!(count(&calls, "open board sequencer.local"), 1, "not opened another way than its row says");
        assert_eq!(wb.apparatus.draft[0].parameters["uart_port"], "COM10", "the row keeps its last-known port");
        let failed = format!("{}; looked again: {tried}", could_not("COM10", STUCK));
        let row = &wb.device_rows()[0];
        assert_eq!((row["state"].as_str(), row["error"].as_str(), wb.apparatus_state()["dirty"].as_bool()), (Some("failed"), Some(failed.as_str()), Some(false)));
        assert!(wb.device_log("board", 10).last().unwrap().ends_with(&format!("] not found: {failed}")), "{:?}", wb.device_log("board", 10));
        assert_eq!(wb.apparatus_state()["report"]["text"], format!("0 devices initialized · 1 failed -- board: {failed}"));
        // What was found is written, and its log says found.
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(calls.borrow().4.last().unwrap().1["uart_port"], "COM10", "the next Apply opens the kept port first");
        event(&mut wb, unopened("board", "COM10", STUCK), &mut host);
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[1].0, result: Ok(json!({"found": {"uart_port": "COM13"}, "note": "board UART found on COM13"})) }, &mut host);
        assert_eq!((wb.apparatus.draft[0].parameters["uart_port"].as_str(), calls.borrow().4.last().unwrap().1["uart_port"].as_str()), (Some("COM13"), Some("COM13")));
        let found = format!("{}; looked again: board UART found on COM13, written into the apparatus -- Save to keep it", could_not("COM10", STUCK));
        assert!(wb.device_log("board", 10).last().unwrap().ends_with(&format!("] found: {found}")));
    }

    /// The restart a `restart_serial_port` asked of the host, last: (ticket, port).
    fn restart_asked(calls: &Rc<RefCell<Calls>>) -> Option<(u64, String)> {
        calls.borrow().0.iter().rev().find_map(|call| call.strip_prefix("restart ")).map(|rest| {
            let (ticket, port) = rest.split_once(' ').unwrap();
            (ticket.parse().unwrap(), port.to_owned())
        })
    }

    /// `restart_serial_port`'s reply, which comes once the host answered.
    fn restart(wb: &mut Workbench, host: &mut FakeHost, device: &str, port: &str) -> Option<Result<Value, String>> {
        wb.apply("restart_serial_port", &json!({"device": device, "port": port}), &Origin::Operator, 9, host);
        wb.take_replies().pop().map(|(_, reply)| reply)
    }

    /// Each port a row's open, and the search that looked for it again, could not open is said with the
    /// system's words once the row failed, and any can have its USB device restarted -- not one another
    /// row binds, nor one only met beside its open in the same plugin process. Restarted, the row opens
    /// again as Apply opens it, and the line says so once it settles.
    #[test]
    fn a_port_that_would_not_open_restarts_its_usb_device_and_the_row_opens_again() {
        let (mut wb, calls, mut host) = ports_rig("refused", &[("n100", "waveform.n100", json!({"port": "COM10"})), ("imu", "waveform.n100", json!({"port": "COM3"}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut wb, Event::Opened { instance: "imu".into(), working_point: json!({}) }, &mut host);
        // Its open could not open its own COM10; COM3 (the imu's) and COM9 (a free port it never names) were met
        // beside it in the same plugin process, and are not this open's.
        event(&mut wb, Event::met_serial_faults("n100", vec![fault(r"\\.\com10", STUCK), fault("COM3", HELD), fault("COM9", HELD)],
            Event::Failed { instance: "n100".into(), error: could_not("COM10", STUCK) }), &mut host);
        assert_eq!(wb.device_rows()[0]["unopened_ports"], json!([]), "looked for again first: nothing offered while it opens");
        let nothing = "RuntimeError: no WHEELTEC N100 streams on the free serial ports (listened to COM10, COM5)";
        event(&mut wb, Event::met_serial_faults("n100", vec![fault("COM10", STUCK), fault("COM5", HELD)],
            Event::Answered { ticket: resolves(&calls)[0].0, result: Err(nothing.into()) }), &mut host);
        let rows = wb.device_rows();
        assert_eq!((rows[0]["state"].as_str(), &rows[0]["unopened_ports"], &rows[1]["unopened_ports"]),
                   (Some("failed"), &json!([{"port": "COM10", "error": STUCK}, {"port": "COM5", "error": HELD}]), &json!([])));
        // Only a port the row could not open, and one restart at a time.
        assert_eq!(restart(&mut wb, &mut host, "n100", "COM9").unwrap().unwrap_err(), "n100: COM9 is not a serial port its open or search could not open");
        assert_eq!(restart(&mut wb, &mut host, "imu", "COM3").unwrap().unwrap_err(), "imu: COM3 is not a serial port its open or search could not open");
        assert_eq!(restart(&mut wb, &mut host, "n100", " com10"), None, "answered once the host has restarted it");
        let (ticket, port) = restart_asked(&calls).unwrap();
        assert_eq!(port, "COM10");
        assert_eq!(wb.apparatus_state()["busy"], "restarting COM10's USB device");
        assert_eq!(apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap_err(), "COM10's USB device is being restarted; try again once that is done");
        assert_eq!(restart(&mut wb, &mut host, "n100", "COM10").unwrap().unwrap_err(), "COM10's USB device is being restarted; try again once that is done");
        let node = r"USB\VID_1A86&PID_7523\5&2F0D1A6F&0&3";
        event(&mut wb, Event::Answered { ticket, result: Ok(json!({"outcome": "restarted", "node": node})) }, &mut host);
        assert_eq!(wb.take_replies().pop().unwrap().1.unwrap(), json!({"device": "n100", "port": "COM10", "restart": {"outcome": "restarted", "node": node}}));
        assert_eq!(count(&calls, "open n100 waveform.n100"), 2, "opened again with the port its row names");
        assert_eq!(wb.apparatus_state()["busy"], "opening n100 again");
        event(&mut wb, Event::Opened { instance: "n100".into(), working_point: json!({}) }, &mut host);
        assert_eq!(wb.apparatus_state()["report"]["text"], "COM10's USB device restarted · n100 opened again · 2 devices loaded");
        assert_eq!(wb.device_rows()[0]["unopened_ports"], json!([]), "the open that followed met nothing");
        let log = wb.device_log("n100", 10);
        assert!(log.iter().any(|line| line.ends_with("] restarting the USB device of COM10 (Windows asks to allow it)")), "{log:?}");
        assert!(log.iter().any(|line| line.ends_with(&format!("] COM10's USB device ({node}) restarted"))), "{log:?}");
    }

    /// A restart that did not happen is said as it was -- declined, the port gone, pnputil's words
    /// -- and the row stays as it stood, still offering it.
    #[test]
    fn a_restart_that_did_not_happen_says_why_and_opens_nothing() {
        let (mut wb, calls, mut host) = ports_rig("restart-outcomes", &[("n100", "waveform.n100", json!({"port": "COM10"}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut wb, unopened("n100", "COM10", STUCK), &mut host);
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[0].0, result: Err("RuntimeError: no WHEELTEC N100 streams on the free serial ports".into()) }, &mut host);
        let node = r"FTDIBUS\VID_0403+PID_6001+A50285BIA\0000";
        for (answer, line, severity) in [
            (Ok(json!({"outcome": "declined", "node": node})), "COM10's USB device was not restarted: the Windows confirmation was declined", "warning"),
            (Ok(json!({"outcome": "absent"})), "COM10 is no longer on this PC: nothing was restarted", "warning"),
            (Ok(json!({"outcome": "failed", "node": node, "words": "Failed to restart device: Access is denied. (pnputil exit code 5)"})),
             "COM10's USB device could not be restarted: Failed to restart device: Access is denied. (pnputil exit code 5)", "error"),
            (Err("the restart could not start".to_owned()), "COM10's USB device could not be restarted: the restart could not start", "error"),
        ] {
            assert_eq!(restart(&mut wb, &mut host, "n100", "COM10"), None);
            event(&mut wb, Event::Answered { ticket: restart_asked(&calls).unwrap().0, result: answer }, &mut host);
            assert!(wb.take_replies().pop().unwrap().1.is_ok());
            assert_eq!((wb.apparatus_state()["report"]["text"].as_str(), wb.apparatus_state()["report"]["severity"].as_str()), (Some(line), Some(severity)));
            assert!(wb.device_log("n100", 1)[0].ends_with(&format!("] {line}")));
            assert_eq!((count(&calls, "open n100 waveform.n100"), &wb.device_rows()[0]["unopened_ports"]), (1, &json!([{"port": "COM10", "error": STUCK}])), "nothing opened: {line}");
            assert_eq!(wb.apparatus_state()["busy"], Value::Null);
        }
    }

    /// The local board on Auto whose Init search could not open its UART opens over JTAG with that
    /// note, and still offers the restart: restarted, it is closed and opened again, and its search
    /// then looks for its UART once more.
    #[test]
    fn a_board_on_jtag_whose_uart_would_not_open_offers_the_restart_and_is_opened_again() {
        let (mut wb, calls, mut host) = ports_rig("unopened-jtag", &[("sequencer", "sequencer.local", json!({}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        let tried = "no board UART on the free ports (tried COM10: could not be opened: Incorrect function. (os error 1))";
        event(&mut wb, Event::met_serial_faults("sequencer", vec![fault("COM10", STUCK)],
            Event::Answered { ticket: resolves(&calls)[0].0, result: Ok(json!({"found": {}, "note": tried})) }), &mut host);
        event(&mut wb, Event::Opened { instance: "sequencer".into(), working_point: json!({"note": "opened over JTAG-to-AXI under Auto, not its UART"}) }, &mut host);
        assert_eq!((wb.device_rows()[0]["state"].as_str(), &wb.device_rows()[0]["unopened_ports"]), (Some("open"), &json!([{"port": "COM10", "error": STUCK}])));
        assert_eq!(restart(&mut wb, &mut host, "sequencer", "COM10"), None);
        event(&mut wb, Event::Answered { ticket: restart_asked(&calls).unwrap().0, result: Ok(json!({"outcome": "restarted", "node": r"USB\VID_10C4&PID_EA60\0001"})) }, &mut host);
        assert_eq!(count(&calls, "close sequencer"), 1, "closed to open again");
        event(&mut wb, Event::Closed { instance: "sequencer".into(), error: None }, &mut host);
        assert_eq!(resolves(&calls).len(), 2, "its UART is looked for again");
        event(&mut wb, Event::Answered { ticket: resolves(&calls)[1].0, result: Ok(json!({"found": {"uart_port": "COM10"}, "note": "board UART found on COM10"})) }, &mut host);
        event(&mut wb, Event::Opened { instance: "sequencer".into(), working_point: json!({}) }, &mut host);
        assert_eq!(wb.apparatus_state()["report"]["text"], "COM10's USB device restarted · sequencer opened again · 1 device loaded · \
                   sequencer: board UART found on COM10, written into the apparatus -- Save to keep it");
    }

    /// A Reconnect whose port would not open offers the restart as an open does; the next try begins with none.
    #[test]
    fn a_reconnect_whose_port_would_not_open_offers_the_restart() {
        let (mut wb, calls, mut host) = ports_rig("unopened-reconnect", &[("n100", "waveform.n100", json!({"port": "COM10"}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut wb, Event::Opened { instance: "n100".into(), working_point: json!({}) }, &mut host);
        let gone = |call: &str, error: &str| Event::Disconnected { instance: "n100".into(), call: call.into(), error: error.into() };
        let offered = |wb: &Workbench| { let row = wb.device_rows().remove(0); (row["state"].clone(), row["unopened_ports"].clone()) };
        event(&mut wb, gone("read", "SerialException: the port is gone"), &mut host);
        assert_eq!(offered(&wb), (json!("disconnected"), json!([])));
        wb.apply("reconnect_device", &json!({"device": "n100"}), &Origin::Operator, 7, &mut host);
        let failed = could_not("COM10", STUCK);
        event(&mut wb, gone("reconnect", &failed), &mut host);
        event(&mut wb, Event::met_serial_faults("n100", vec![fault("COM10", STUCK), fault("COM3", HELD)],
            Event::Answered { ticket: asked(&calls, "reconnect"), result: Err(failed.clone()) }), &mut host);
        assert_eq!(offered(&wb), (json!("disconnected"), json!([{"port": "COM10", "error": STUCK}])));
        wb.apply("reconnect_device", &json!({"device": "n100"}), &Origin::Operator, 8, &mut host);
        assert_eq!(offered(&wb).1, json!([]));
        event(&mut wb, Event::met_serial_faults("n100", vec![fault("COM10", STUCK)],
            Event::Answered { ticket: asked(&calls, "reconnect"), result: Err(failed) }), &mut host);
        wb.take_replies();
        assert_eq!(restart(&mut wb, &mut host, "n100", "COM10"), None);
        event(&mut wb, Event::Answered { ticket: restart_asked(&calls).unwrap().0, result: Ok(json!({"outcome": "restarted", "node": r"USB\VID_1A86&PID_7523\5&2F0D1A6F&0&3"})) }, &mut host);
        event(&mut wb, Event::Closed { instance: "n100".into(), error: None }, &mut host);
        event(&mut wb, Event::Opened { instance: "n100".into(), working_point: json!({}) }, &mut host);
        assert_eq!((offered(&wb), count(&calls, "open n100 waveform.n100")), ((json!("open"), json!([])), 2));
    }

    /// The lab's case: the board's named COM10 is stuck; looked for again, nothing answers (COM10 stuck
    /// still, COM13 silent, COM3 the imu's and never probed), so it fails and the row keeps COM10. It
    /// offers COM10's restart -- the port it names and searched on -- and no other; restarted, it is
    /// opened again on the COM10 its row still names.
    #[test]
    fn the_board_that_kept_its_stuck_port_offers_its_restart_and_opens_on_it_again() {
        let (mut wb, calls, mut host) = ports_rig("unopened-kept", &[("board", "sequencer.local", json!({"uart_port": "COM10"})), ("imu", "waveform.n100", json!({"port": "COM3"}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut wb, Event::Opened { instance: "imu".into(), working_point: json!({}) }, &mut host);
        event(&mut wb, unopened("board", "COM10", STUCK), &mut host);
        let tried = "no board UART on the free ports (tried COM10: could not be opened: Incorrect function. (os error 1); COM13: opened, no matching board: UART reply timed out)";
        event(&mut wb, Event::met_serial_faults("board", vec![fault("COM10", STUCK), fault("COM3", HELD)],
            Event::Answered { ticket: resolves(&calls)[0].0, result: Ok(json!({"found": {}, "note": tried})) }), &mut host);
        assert_eq!(wb.apparatus.draft[0].parameters["uart_port"], "COM10", "the row keeps its port");
        let rows = wb.device_rows();
        assert_eq!((rows[0]["state"].as_str(), &rows[0]["unopened_ports"], &rows[1]["unopened_ports"]), (Some("failed"), &json!([{"port": "COM10", "error": STUCK}]), &json!([])));
        assert_eq!(restart(&mut wb, &mut host, "board", "COM10"), None);
        event(&mut wb, Event::Answered { ticket: restart_asked(&calls).unwrap().0, result: Ok(json!({"outcome": "restarted", "node": r"USB\VID_1A86&PID_7523\5&2F0D1A6F&0&3"})) }, &mut host);
        assert_eq!((resolves(&calls).len(), calls.borrow().4.last().unwrap().1["uart_port"].as_str()), (1, Some("COM10")), "opened on the port its row names");
        event(&mut wb, Event::Opened { instance: "board".into(), working_point: json!({}) }, &mut host);
        assert_eq!(wb.apparatus_state()["report"]["text"], "COM10's USB device restarted · board opened again · 2 devices loaded");
        assert_eq!(wb.device_rows()[0]["unopened_ports"], json!([]));
    }

    /// Two rows to be found are found one after the other, the second passing over what the first found.
    #[test]
    fn rows_to_be_found_are_found_one_at_a_time() {
        let (mut wb, calls, mut host) = ports_rig("resolve-order", &[("board", "sequencer.local", json!({})), ("board2", "sequencer.local", json!({}))]);
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        let asked = resolves(&calls);
        assert_eq!((asked.len(), &asked[0].1["instance"], &asked[0].1["excluded"]), (1, &json!("board"), &json!([])));
        event(&mut wb, Event::Answered { ticket: asked[0].0, result: Ok(json!({"found": {"uart_port": "COM5"}, "note": ""})) }, &mut host);
        let asked = resolves(&calls);
        assert_eq!((asked.len(), &asked[1].1["instance"], &asked[1].1["excluded"]), (2, &json!("board2"), &json!(["serial:COM5"])));
        event(&mut wb, Event::Answered { ticket: asked[1].0, result: Ok(json!({"found": {"uart_port": "COM6"}, "note": ""})) }, &mut host);
        assert_eq!((count(&calls, "open board sequencer.local"), count(&calls, "open board2 sequencer.local")), (1, 1));
        let ports: Vec<&Value> = wb.apparatus.draft.iter().map(|entry| &entry.parameters["uart_port"]).collect();
        assert_eq!(ports, [&json!("COM5"), &json!("COM6")]);
    }

    /// A row stops waiting when it is shut down or taken out by Apply: its resolve's late answer opens
    /// and pins nothing, and the next row is asked only once that answer is in (two never probe at once).
    #[test]
    fn a_row_taken_out_while_it_is_found_opens_nothing() {
        let (mut wb, calls, mut host) = ports_rig("resolve-cancel", &[("board", "sequencer.local", json!({})), ("n100", "waveform.n100", json!({"port": "COM3"}))]);
        let found = || Ok(json!({"found": {"uart_port": "COM5"}, "note": "board UART found on COM5"}));
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        let first = resolves(&calls)[0].0;
        apply(&mut wb, &mut host, "shut_down_devices", json!({})).unwrap();
        assert_eq!(count(&calls, "close board"), 0, "nothing was opened to close");
        event(&mut wb, Event::Closed { instance: "n100".into(), error: None }, &mut host);
        assert_eq!(wb.apparatus_state()["report"]["text"], "devices shut down");
        event(&mut wb, Event::Answered { ticket: first, result: found() }, &mut host);
        assert_eq!((count(&calls, "open board sequencer.local"), wb.apparatus.draft[0].parameters["uart_port"].as_str()), (0, Some("")));
        // Apply takes it out while it is found; a row added meanwhile waits for that answer.
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut wb, Event::Opened { instance: "n100".into(), working_point: json!({}) }, &mut host);
        let second = resolves(&calls)[1].0;
        apply(&mut wb, &mut host, "remove_device", json!({"device": "board"})).unwrap();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        assert!(!wb.devices.contains_key("board") && count(&calls, "close board") == 0);
        apply(&mut wb, &mut host, "add_device", json!({"type_id": "sequencer.local", "instance_id": "board2"})).unwrap();
        apply(&mut wb, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(resolves(&calls).len(), 2, "the next waits for the answer still out");
        event(&mut wb, Event::Answered { ticket: second, result: found() }, &mut host);
        let asked = resolves(&calls);
        assert_eq!((asked.len(), &asked[2].1["instance"]), (3, &json!("board2")));
        assert_eq!(count(&calls, "open board sequencer.local"), 0);
    }

    /// v2: a row can always be started again; a node whose plugin process was lost opens again on check or Start.
    #[test]
    fn a_node_whose_plugin_was_lost_opens_again() {
        let (_root, mut workbench, calls, mut host) = rig("audit-reopen", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        event(&mut workbench,Event::Failed { instance: node_instance("camera_measurement"), error: "the plugin process exited".into() }, &mut host);
        let started = apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        assert_eq!((started["phase"].as_str(), count(&calls, "open node/camera_measurement camera_measurement")), (Some("checking"), 2));
        event(&mut workbench,Event::Opened { instance: node_instance("camera_measurement"), working_point: Value::Null }, &mut host);
        assert_eq!(calls.borrow().1.last().unwrap().run, "camera_measurement#1", "the Start goes once it is open");
    }

    /// The draft queries: `admit` is asked, its answers and any failed query are the draft's issues.
    #[test]
    fn what_only_the_plugin_can_admit_is_a_draft_issue() {
        let mut catalog = catalog();
        for item in catalog["types"].as_array_mut().unwrap().iter_mut().filter(|item| item["type_id"] == "camera_measurement") {
            item["node"]["queries"] = json!(["declare_outputs", "admit"]);
        }
        let (_root, mut workbench, calls, mut host) = rig("audit-admit", catalog);
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        assert_eq!(apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap()["phase"], "checking");
        event(&mut workbench,Event::Answered { ticket: asked(&calls, "admit"), result: Ok(json!(["Frames per cycle exceeds the pulse's frames"])) }, &mut host);
        event(&mut workbench,Event::Answered { ticket: asked(&calls, "declare_outputs"), result: Err("boom".into()) }, &mut host);
        let issues = workbench.state(&host)["logic"][0]["issues"].clone();
        assert_eq!(issues, json!(["Frames per cycle exceeds the pulse's frames", "declare_outputs: boom"]));
        assert!(calls.borrow().1.is_empty(), "the Start that waited is refused, not run");
    }

    /// v2 LogicCandidate / finalize(draft=running): a start queued behind another run, the draft
    /// edited meanwhile, still claims and passes what its own configuration named.
    #[test]
    fn a_queued_start_keeps_what_its_configuration_named() {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().extend([
            json!({"type_id": "rf.virtual", "kind": "device", "family": "rf", "label": "Virtual RF", "capabilities": ["rf.source"], "parameters": []}),
            json!({"type_id": "device_scan", "kind": "node", "label": "Device scan", "parameters": [{"name": "plan", "type": "text", "label": "Plan", "default": ""}],
                   "node": {"node_kind": "measurement", "outputs": [], "queries": ["resolve_device_claims"]}})]);
        let root = scratch("audit-frozen");
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "add_device", json!({"type_id": "rf.virtual", "instance_id": "rf"})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        event(&mut workbench,Event::Opened { instance: "rf".into(), working_point: json!({"tunable": true}) }, &mut host);
        add_open_node(&mut workbench, &mut host, json!({"type_id": "device_scan", "values": {"plan": "device:rf:frequency"}}));
        let named = |field: &str| json!({"tunable:rf": {"instance": "rf", "fields": [field]}});
        event(&mut workbench,Event::Answered { ticket: asked(&calls, "resolve_device_claims"), result: Ok(named("frequency")) }, &mut host);
        apply(&mut workbench, &mut host, "start_node", json!({"node": "device_scan"})).unwrap();
        // A Restart waits for its own run: queued, edited meanwhile, then started with what it was started with.
        assert_eq!(apply(&mut workbench, &mut host, "start_node", json!({"node": "device_scan"})).unwrap()["phase"], "preparing");
        apply(&mut workbench, &mut host, "edit_node", json!({"node": "device_scan", "values": {"plan": "device:rf:amplitude"}})).unwrap();
        event(&mut workbench,Event::Answered { ticket: asked(&calls, "resolve_device_claims"), result: Ok(named("amplitude")) }, &mut host);
        event(&mut workbench,Event::RunFinished { run: "device_scan#1".into(), outcome: "stopped".into(), error: None, generation: None }, &mut host);
        let spec = calls.borrow().1.last().cloned().unwrap();
        assert_eq!((spec.run.as_str(), spec.values["plan"].as_str(), spec.devices.get("tunable:rf").map(String::as_str)),
                   ("device_scan#2", Some("device:rf:frequency"), Some("rf")));
        assert!(spec.shared.contains("tunable:rf"), "a device the draft names is shared, its fields protected");
        assert_eq!(workbench.run("device_scan#2").unwrap().claims[0].protected, Some(vec!["frequency".to_owned()]));
    }

    /// v2 runtime claims are not exclusive: a scan of the camera its acquisition uses keeps running.
    #[test]
    fn a_scan_of_its_acquisition_camera_runs() {
        let mut catalog = catalog();
        for item in catalog["types"].as_array_mut().unwrap().iter_mut().filter(|item| item["type_id"] == "seamless_scan") {
            item["node"]["queries"] = json!(["resolve_device_claims"]);
        }
        let (_root, mut workbench, calls, mut host) = rig("audit-shared", catalog);
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        add_open_node(&mut workbench, &mut host, json!({"type_id": "occupancy"}));
        add_open_node(&mut workbench, &mut host, json!({"type_id": "seamless_scan", "values": {"acquisition_logic": "camera_measurement"},
            "source_signal": "@logic/camera_measurement/frames"}));
        event(&mut workbench,Event::Answered { ticket: asked(&calls, "resolve_device_claims"),
            result: Ok(json!({"tunable:mot_camera": {"instance": "mot_camera", "fields": ["exposure_seconds"]}})) }, &mut host);
        apply(&mut workbench, &mut host, "start_node", json!({"node": "seamless_scan"})).unwrap();
        event(&mut workbench,Event::RunStarted { run: "seamless_scan#1".into() }, &mut host);
        event(&mut workbench,Event::RunAcquire { run: "seamless_scan#1".into(), ticket: 7, node: "camera_measurement".into(), completion: "ready".into() }, &mut host);
        assert_eq!(workbench.run("seamless_scan#1").unwrap().state, "running");
        assert_eq!(calls.borrow().1.last().unwrap().run, "camera_measurement#1");
        // While the Task runs, only its own acquisition chain starts.
        event(&mut workbench,Event::RunAcquire { run: "seamless_scan#1".into(), ticket: 8, node: "occupancy".into(), completion: "ready".into() }, &mut host);
        assert_eq!(count(&calls, "acquired seamless_scan#1 8 false"), 1);
        // A run asked to stop starts nothing more.
        apply(&mut workbench, &mut host, "stop_node", json!({"node": "seamless_scan"})).unwrap();
        event(&mut workbench,Event::RunAcquire { run: "seamless_scan#1".into(), ticket: 9, node: "camera_measurement".into(), completion: "ready".into() }, &mut host);
        assert_eq!(count(&calls, "acquired seamless_scan#1 9 false"), 1);
    }

    /// v2: Stop always reaches the run, and a request made after it is the Stop, never shown.
    #[test]
    fn every_stop_is_sent_and_a_request_after_it_is_answered_as_stopped() {
        let (_root, mut workbench, calls, mut host) = rig("audit-stop", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "stop_node", json!({"node": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "stop_node", json!({"node": "camera_measurement"})).unwrap();
        assert_eq!(count(&calls, "stop camera_measurement#1"), 2);
        event(&mut workbench,Event::RunRequest { run: "camera_measurement#1".into(), request: json!({"request": "camera_measurement#1:4", "kind": "point-selection"}) }, &mut host);
        assert_eq!(count(&calls, "answer camera_measurement#1 camera_measurement#1:4 false"), 1);
        assert!(workbench.run("camera_measurement#1").unwrap().request.is_none());
    }

    /// A run the plugin host had to stop (its code never looked at Stop) says where it was, once, as
    /// its end line; a run that left as asked ends on the plain line.
    #[test]
    fn a_stop_the_host_enforced_says_where_the_run_was() {
        let (_root, mut workbench, _calls, mut host) = rig("audit-stop-enforced", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "stop_node", json!({"node": "camera_measurement"})).unwrap();
        let said = "Stop was not answered within 2 s; the host stopped the run at zlc_atom.nodes.x.analysis:212 (fit)";
        event(&mut workbench, Event::RunFinished { run: "camera_measurement#1".into(), outcome: "stopped".into(),
            error: Some(json!({"kind": "cancelled", "message": said})), generation: None }, &mut host);
        assert_eq!(workbench.console_report, (format!("camera_measurement stopped: {said}"), "warning"));
        let run = workbench.run("camera_measurement#1").unwrap();
        assert_eq!((run.state.as_str(), run.error.as_deref()), ("stopped", Some(said)));

        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "stop_node", json!({"node": "camera_measurement"})).unwrap();
        event(&mut workbench, Event::RunFinished { run: "camera_measurement#2".into(), outcome: "stopped".into(), error: None, generation: None }, &mut host);
        assert_eq!(workbench.console_report, ("camera_measurement stopped".to_owned(), "task"));
    }

    /// v2: a physical axis set by hand is confirmed by the operator only; anyone may cancel it.
    #[test]
    fn a_manual_axis_is_answered_by_the_operator() {
        let (_root, mut workbench, _calls, mut host) = rig("audit-manual", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        event(&mut workbench,Event::RunRequest { run: "camera_measurement#1".into(), request: json!({"request": "r1", "kind": "manual-axis"}) }, &mut host);
        let answer = json!({"node": "camera_measurement", "request": "r1", "response": {}});
        workbench.apply("answer_request", &answer, &Origin::Remote("ai".into()), 1, &mut host);
        assert!(workbench.take_replies().pop().unwrap().1.unwrap_err().starts_with("Physical manual-axis requests cannot be answered here"));
        assert!(apply(&mut workbench, &mut host, "answer_request", answer).is_ok());
    }

    /// v2 field_policy: a claim protects the fields its device couples to the ones it names.
    #[test]
    fn a_protected_field_protects_the_fields_coupled_to_it() {
        let (_root, mut workbench, calls, mut host) = rig("audit-coupled", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 2, &mut host);
        let row = |name: &str, group: [&str; 2]| json!({"field": {"name": name, "type": "float", "label": name, "default": 0.0}, "current": 1.0,
            "live_write": true, "dependency_group": group});
        event(&mut workbench,Event::Answered { ticket: asked(&calls, "fields"),
            result: Ok(json!([row("exposure_seconds", ["exposure_seconds", "gain"]), row("gain", ["gain", "exposure_seconds"])])) }, &mut host);
        assert_eq!(apply(&mut workbench, &mut host, "tune_device", json!({"device": "mot_camera", "field": "gain", "value": 2.0})).unwrap_err(),
                   "gain: Protected by camera_measurement");
    }

    /// A row says at its own level what its thing is and does, and keeps what only its window needs, to draw it,
    /// under `form`: a new key of a row is put on one side or the other. A reading's reply is what the rows say.
    #[test]
    fn a_row_keeps_its_windows_form_apart_from_what_it_says() {
        let (_root, mut workbench, calls, mut host) = rig("row-forms", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        workbench.take_replies();
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 2, &mut host);
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "fields"), result: Ok(json!([
            {"field": {"name": "gain", "type": "float", "label": "Gain", "default": null, "minimum": 0.0, "unit": "dB"}, "current": 2.0, "live_write": true, "dependency_group": ["gain"]}])) }, &mut host);
        let state = workbench.state(&host);
        let keys = |row: &Value| row.as_object().unwrap().keys().cloned().collect::<BTreeSet<_>>();
        let named = |names: &[&str]| names.iter().map(|name| (*name).to_owned()).collect::<BTreeSet<_>>();
        let node = &state["logic"][0];
        assert_eq!(keys(node), named(&["node_id", "name", "type_id", "node_kind", "label", "draft_revision", "values", "source_signal", "device_keys", "artifact_inputs",
            "auto_preview", "outputs", "issues", "can_start", "edited", "can_stop", "state", "status", "phase", "run", "form"]));
        assert_eq!(keys(&node["form"]), named(&["description", "source_label", "source_gate", "source_choices", "source_tree", "device_choices", "device_labels", "device_gates",
            "artifact_specs", "selector_fields", "preview_offered", "editor_facts", "editor_facts_error", "editor_facts_pending", "controls"]));
        let device = state["devices"].as_array().unwrap().iter().find(|row| row["instance_id"] == "mot_camera").unwrap();
        assert_eq!(keys(&device["form"]), named(&["controls", "control_window", "policy"]));
        let field = &device["fields"][0];
        assert_eq!(zlc_core::rows::facts(field), json!({"name": "gain", "label": "Gain", "current": 2.0, "unit": "dB", "editable": true, "reason": ""}));
        assert!(keys(&field["form"]).iter().all(|key| field.get(key).is_none()), "said once: {field}");
        assert_eq!((&field["form"]["kind"], &field["form"]["minimum"]), (&json!("number"), &json!(0.0)));
        // The types that could be added are a list of their own, and what the reading answered is what the rows say.
        assert!(state["device_types"].as_array().unwrap().iter().any(|item| item["type_id"] == "camera.virtual_mot") && state["apparatus"].get("types").is_none());
        let reply = workbench.take_replies().into_iter().find(|(request, _)| *request == 2).unwrap().1.unwrap();
        assert_eq!(reply, json!({"device": "mot_camera", "fields": [zlc_core::rows::facts(field)]}));
    }

    /// The list says what each type is for; what one takes is told of the one named.
    #[test]
    fn a_plugin_type_comes_whole_when_it_is_named() {
        let (_root, mut workbench, _calls, mut host) = rig("list-plugins", catalog());
        let mut ask = |params: Value| {
            workbench.apply("list_plugins", &params, &Origin::Operator, 5, &mut host);
            workbench.take_replies().into_iter().find(|(request, _)| *request == 5).unwrap().1
        };
        let all = ask(json!({})).unwrap();
        let camera = |said: &Value| said["types"].as_array().unwrap().iter().find(|row| row["type_id"] == "camera.virtual_mot").unwrap().clone();
        assert!(all["types"].as_array().unwrap().len() > 1 && camera(&all)["label"] == "Virtual MOT camera" && camera(&all).get("parameters").is_none(), "{all}");
        let one = ask(json!({"type_id": "camera.virtual_mot"})).unwrap();
        assert_eq!((one["types"].as_array().unwrap().len(), &camera(&one)["parameters"][0]["name"], &one["errors"]), (1, &json!("exposure_seconds"), &all["errors"]));
        assert!(ask(json!({"type_id": "camera"})).unwrap_err().starts_with("No plugin type \"camera\""));
    }

    /// A derived field (a stage's state) is a reading: Device Control shows it and never tunes it.
    #[test]
    fn a_derived_device_field_is_read_only() {
        let (_root, mut workbench, calls, mut host) = rig("audit-derived", catalog());
        workbench.apply("read_device", &json!({"device": "mot_camera"}), &Origin::Operator, 2, &mut host);
        event(&mut workbench,Event::Answered { ticket: asked(&calls, "fields"), result: Ok(json!([
            {"field": {"name": "state", "type": "str", "label": "State", "default": null, "derived": true}, "current": "READY from MOVING",
             "live_write": false, "dependency_group": ["state"]},
            {"field": {"name": "position", "type": "float", "label": "Position", "default": null, "minimum": 0.0, "maximum": 25.0, "unit": "mm"},
             "current": 12.0, "live_write": true, "dependency_group": ["position"]}])) }, &mut host);
        let row = workbench.device_rows().into_iter().find(|row| row["instance_id"] == "mot_camera").unwrap();
        let fields = row["fields"].as_array().unwrap();
        assert_eq!((&fields[0]["form"]["current_text"], &fields[0]["editable"], &fields[0]["reason"], &fields[0]["form"]["status"]),
                   (&json!("READY from MOVING"), &json!(false), &json!("Read from the device"), &json!("Read only")));
        assert_eq!((&fields[1]["editable"], &fields[1]["form"]["status"]), (&json!(true), &json!("Ready")));
        assert_eq!(apply(&mut workbench, &mut host, "tune_device", json!({"device": "mot_camera", "field": "state", "value": "READY"})).unwrap_err(),
                   "state: Read from the device");
    }

    /// v2 InstallationConfig, v2 discover: two devices of one name do not open; a scan waits for a device change.
    #[test]
    fn a_draft_with_two_devices_of_one_name_does_not_open_and_a_scan_waits_for_init() {
        let mut catalog = catalog();
        for item in catalog["types"].as_array_mut().unwrap().iter_mut().filter(|item| item["type_id"] == "camera.virtual_mot") { item["queries"] = json!(["discover"]); }
        let root = scratch("audit-names");
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        for id in ["a", "b"] { apply(&mut workbench, &mut host, "add_device", json!({"type_id": "camera.virtual_mot", "instance_id": id})).unwrap(); }
        apply(&mut workbench, &mut host, "edit_device", json!({"device": "b", "role": "a"})).unwrap();
        assert_eq!(apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap_err(), "this apparatus cannot be initialized: duplicate device role: ['a']");
        apply(&mut workbench, &mut host, "edit_device", json!({"device": "b", "role": "b"})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        assert_eq!(apply(&mut workbench, &mut host, "discover_devices", json!({})).unwrap_err(), "finish the current device change before scanning hardware");
    }

    /// v2 device maintenance waits 30 s for the runs it stops, then leaves the device as it is and says who it waited for.
    #[test]
    fn an_apply_waits_thirty_seconds_for_the_runs_it_stops() {
        let (_root, mut workbench, _calls, mut host) = rig("audit-wait", catalog());
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        apply(&mut workbench, &mut host, "edit_device", json!({"device": "mot_camera", "parameters": {"exposure_seconds": 0.07}})).unwrap();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        workbench.poll(std::time::Instant::now(), &mut host);
        assert_eq!(workbench.apparatus_state()["busy"], "applying device changes");
        workbench.poll(std::time::Instant::now() + std::time::Duration::from_secs(31), &mut host);
        let state = workbench.apparatus_state();
        assert_eq!((state["busy"].clone(), state["report"]["text"].clone(), state["action"].clone()),
                   (Value::Null, json!("device changes did not apply: device maintenance still waits for camera_measurement"), json!("apply")));
    }

    /// A scan plays for its shots: started with nothing to take them it would play in vain and end by blaming the camera.
    #[test]
    fn a_scan_whose_source_does_not_run_does_not_play() {
        let (root, mut wb, calls, mut host) = rig("sourceless", catalog());
        std::fs::write(root.join("calibration.json"), "{}").unwrap();
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        add_open_node(&mut wb, &mut host, json!({"type_id": "occupancy", "source_signal": "@logic/camera_measurement/frames",
            "artifact_inputs": {"calibrations": [{"path": "calibration.json", "frames": ["rest"]}]}}));
        add_open_node(&mut wb, &mut host, json!({"type_id": "seamless_scan", "source_signal": "@logic/occupancy/occupied"}));
        let scan = json!({"node": "seamless_scan"});
        assert_eq!(apply(&mut wb, &mut host, "start_node", scan.clone()).unwrap_err(),
                   "occupancy does not run: start it first; camera_measurement does not run: choose it as Acquisition, or start it first");
        apply(&mut wb, &mut host, "start_node", json!({"node": "occupancy"})).unwrap();
        // The camera started by hand, or by the scan itself.
        apply(&mut wb, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        apply(&mut wb, &mut host, "start_node", scan.clone()).unwrap();
        assert!(at(&calls, "start seamless_scan#1").is_some());
        for (node, run) in [("seamless_scan", "seamless_scan#1"), ("camera_measurement", "camera_measurement#1")] {
            apply(&mut wb, &mut host, "stop_node", json!({"node": node})).unwrap();
            finished(&mut wb, &mut host, run);
        }
        assert!(apply(&mut wb, &mut host, "start_node", scan.clone()).unwrap_err().starts_with("camera_measurement does not run"));
        apply(&mut wb, &mut host, "edit_node", json!({"node": "seamless_scan", "values": {"acquisition_logic": "camera_measurement"}})).unwrap();
        apply(&mut wb, &mut host, "start_node", scan).unwrap();
        assert!(at(&calls, "start seamless_scan#2").is_some());
    }

    /// A client's command, asked as `request`: what it is told by then, and nothing when it is still owed its reply.
    fn client(workbench: &mut Workbench, host: &mut FakeHost, name: &str, params: Value, request: u64) -> Option<Result<Value, String>> {
        workbench.take_replies();
        workbench.apply(name, &params, &Origin::Remote("ai".into()), request, host);
        settle(workbench, host);
        told(workbench, request)
    }

    fn told(workbench: &mut Workbench, request: u64) -> Option<Result<Value, String>> {
        workbench.take_replies().into_iter().find(|(asked, _)| *asked == request).map(|(_, reply)| reply)
    }

    fn finished(workbench: &mut Workbench, host: &mut FakeHost, run: &str) {
        event(workbench, Event::RunFinished { run: run.into(), outcome: "stopped".into(), error: None, generation: None }, host);
    }

    /// A client is told how the Start, Stop or change it asked for came out; the window, at once, that it was taken.
    #[test]
    fn a_client_is_told_how_its_node_command_came_out() {
        let mut catalog = catalog();
        catalog["types"][2]["node"]["queries"] = json!(["admit"]);
        let (root, mut wb, calls, mut host) = rig("outcomes", catalog);
        std::fs::write(root.join("calibration.json"), "{}").unwrap();
        let checked = |wb: &mut Workbench, host: &mut FakeHost, found: Value| event(wb, Event::Answered { ticket: asked(&calls, "admit"), result: Ok(found) }, host);
        // A draft: once its plugin is open and has checked it, with what keeps it from starting.
        let wrong = "Frames per cycle exceeds the pulse's frames";
        assert_eq!(client(&mut wb, &mut host, "add_node", json!({"type_id": "camera_measurement"}), 11), None, "its plugin is still to open");
        event(&mut wb, Event::Opened { instance: node_instance("camera_measurement"), working_point: Value::Null }, &mut host);
        assert_eq!(told(&mut wb, 11), None, "its draft is still being checked");
        checked(&mut wb, &mut host, json!([wrong]));
        assert_eq!(told(&mut wb, 11), Some(Ok(json!({"node": "camera_measurement", "issues": [wrong]}))));
        // A Start: refused by the check, taken back meanwhile, begun, begun again once the last run has ended.
        let camera = json!({"node": "camera_measurement"});
        assert_eq!(client(&mut wb, &mut host, "start_node", camera.clone(), 12), Some(Err(format!("Draft: {wrong}"))));
        let edited = json!({"node": "camera_measurement", "values": {"repeat": 3}});
        assert!(apply(&mut wb, &mut host, "edit_node", edited).is_ok(), "the window's is answered while it is checked");
        assert_eq!(client(&mut wb, &mut host, "start_node", camera.clone(), 13), None);
        wb.apply("stop_node", &camera, &Origin::Operator, 1, &mut host);
        assert_eq!(told(&mut wb, 13), Some(Err("camera_measurement was stopped before it began".into())));
        assert_eq!(client(&mut wb, &mut host, "start_node", camera.clone(), 14), None);
        checked(&mut wb, &mut host, json!([]));
        assert_eq!(told(&mut wb, 14), Some(Ok(json!({"node": "camera_measurement", "run": "camera_measurement#1"}))));
        event(&mut wb, Event::RunStarted { run: "camera_measurement#1".into() }, &mut host);
        assert_eq!(client(&mut wb, &mut host, "start_node", camera.clone(), 15), None, "the run it replaces has not ended");
        finished(&mut wb, &mut host, "camera_measurement#1");
        assert_eq!(told(&mut wb, 15), Some(Ok(json!({"node": "camera_measurement", "run": "camera_measurement#2"}))));
        // A processor has no run until its source's next: it follows.
        add_open_node(&mut wb, &mut host, json!({"type_id": "occupancy", "source_signal": "@logic/camera_measurement/frames",
            "artifact_inputs": {"calibrations": [{"path": "calibration.json", "frames": ["rest"]}]}}));
        assert_eq!(client(&mut wb, &mut host, "start_node", json!({"node": "occupancy"}), 16), Some(Ok(json!({"node": "occupancy", "phase": "following"}))));
        // A Stop: once the run has ended; past its time, what the command said, and that it is not all.
        assert_eq!(client(&mut wb, &mut host, "stop_node", camera.clone(), 17), None);
        wb.poll(std::time::Instant::now() + std::time::Duration::from_secs(31), &mut host);
        assert_eq!(told(&mut wb, 17), Some(Ok(json!({"node": "camera_measurement", "stopping": true, "timed_out": true}))));
        assert_eq!(client(&mut wb, &mut host, "stop_node", camera.clone(), 18), None);
        assert_eq!(client(&mut wb, &mut host, "remove_node", camera.clone(), 19), None);
        finished(&mut wb, &mut host, "camera_measurement#2");
        let replies: BTreeMap<u64, Result<Value, String>> = wb.take_replies().into_iter().collect();
        assert_eq!(replies, BTreeMap::from([(18, Ok(json!({"node": "camera_measurement", "run": "camera_measurement#2", "state": "stopped"}))),
            (19, Ok(json!({"node": "camera_measurement", "removed": true})))]));
        assert_eq!(client(&mut wb, &mut host, "stop_node", json!({"node": "occupancy"}), 20), Some(Ok(json!({"node": "occupancy", "stopping": false}))), "nothing of it ran");
        assert!(!wb.owes());
    }

    /// Stop all is over for a client when every run has ended and every output is safe; for the window, which shows the
    /// runs as they end, when the outputs are; and an output that is not is told at once.
    #[test]
    fn a_client_is_told_how_its_stop_of_everything_came_out() {
        let (_root, mut wb, _calls, mut host) = rig("outcomes-stop", catalog());
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        let robot = Origin::Remote("ai".into());
        let started = |wb: &mut Workbench, host: &mut FakeHost| {
            apply(wb, host, "start_node", json!({"node": "camera_measurement"})).unwrap();
            wb.take_replies();
            wb.node("camera_measurement").unwrap().run.clone().unwrap()
        };
        let run = started(&mut wb, &mut host);
        wb.stop_everything(&robot, 11, &mut host);
        wb.stop_everything(&Origin::Operator, 1, &mut host);
        wb.made_safe(11, &[], &host);
        wb.made_safe(1, &[], &host);
        assert_eq!(wb.take_replies(), [(1, Ok(json!({"outputs": "safe"})))]);
        finished(&mut wb, &mut host, &run);
        assert_eq!(told(&mut wb, 11), Some(Ok(json!({"outputs": "safe", "runs": {run: "stopped"}}))));
        started(&mut wb, &mut host);
        wb.stop_everything(&robot, 12, &mut host);
        wb.made_safe(12, &["rf: no answer".to_owned()], &host);
        assert_eq!(told(&mut wb, 12), Some(Err("Not every output reported safe: rf: no answer".into())));
        assert!(!wb.owes());
    }

    /// A Start refused is told as that, also when the source its node still follows begins its next run meanwhile.
    #[test]
    fn a_client_is_told_how_its_restart_of_a_follower_came_out() {
        let mut catalog = catalog();
        catalog["types"][3]["node"]["artifact_inputs"] = json!([]);
        let (_root, mut wb, _calls, mut host) = rig("outcomes-restart", catalog);
        add_open_node(&mut wb, &mut host, json!({"type_id": "occupancy", "source_signal": "@logic/camera_measurement/frames"}));
        let occupancy = json!({"node": "occupancy"});
        assert_eq!(client(&mut wb, &mut host, "start_node", occupancy.clone(), 11), Some(Ok(json!({"node": "occupancy", "phase": "following"}))));
        let order = wb.node("occupancy").unwrap().follow.as_ref().unwrap().order;
        wb.apply("start_node", &occupancy, &Origin::Remote("ai".into()), 12, &mut host);
        let ticket = wb.node("occupancy").unwrap().preparing.unwrap();
        wb.on_event(Event::Followed { instance: node_instance("occupancy"), order, hosted: "next".into(), of: some_run() }, &mut host);
        assert_eq!(wb.node("occupancy").unwrap().run.as_deref(), Some("occupancy#1"));
        assert_eq!(told(&mut wb, 12), None);
        wb.on_event(Event::Answered { ticket, result: Err("not now".into()) }, &mut host);
        assert_eq!(told(&mut wb, 12), Some(Err("not now".into())));
    }

    /// What this board knows of what is to come.
    fn known(workbench: &Workbench) -> Known<'static> { Known { begin: workbench.to_begin(), come: workbench.to_come(), made: Vec::new(), rests: &|_| None } }
    fn due(workbench: &Workbench, node: &str, runtime: &Runtime) -> Due { workbench.due(node, None, runtime, &known(workbench)).unwrap() }
    fn came(workbench: &Workbench, due: &Due, runtime: &Runtime) -> Option<Result<String, String>> {
        workbench.came(due, runtime, &known(workbench)).map(|came| came.map(|run| run.id.clone()))
    }

    /// Of a processor, the run that is made of all there was of its source as the wait was asked is the one waited for: a
    /// Start its source had been given counts, and what the window was told by the time that is looked at does not.
    #[test]
    fn a_processor_is_waited_for_by_the_run_of_its_source() {
        const FRAMES: &str = "@logic/camera_measurement/frames";
        let mut catalog = catalog();
        catalog["types"][3]["node"]["artifact_inputs"] = json!([]);
        let (_root, mut wb, _calls, mut host) = rig("wait-follower", catalog);
        let runtime = Runtime::new();
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        add_open_node(&mut wb, &mut host, json!({"type_id": "occupancy", "source_signal": FRAMES}));
        assert_eq!(wb.due("occupancy", None, &runtime, &known(&wb)).err().unwrap(), "occupancy has no run to wait for, and none was asked for");
        apply(&mut wb, &mut host, "start_node", json!({"node": "occupancy"})).unwrap();
        // There is nothing to make a run of.
        assert_eq!(came(&wb, &due(&wb, "occupancy", &runtime), &runtime), Some(Err(format!("No run of occupancy came: nothing newer came of {FRAMES}"))));
        // The camera's Start is accepted; its run begins, and then what is made of that.
        let ask_camera = |wb: &mut Workbench, host: &mut FakeHost| {
            wb.apply("start_node", &json!({"node": "camera_measurement"}), &Origin::Operator, 1, host);
            wb.node("camera_measurement").unwrap().preparing.unwrap()
        };
        let begun = |wb: &mut Workbench, host: &mut FakeHost, ticket: u64| {
            let started = runtime.starting([FRAMES.into()]);
            event(wb, Event::Answered { ticket, result: Ok(json!({"prepared": "test"})) }, host);
            started
        };
        let ticket = ask_camera(&mut wb, &mut host);
        let first = due(&wb, "occupancy", &runtime);
        assert_eq!(came(&wb, &first, &runtime), None);
        let started = begun(&mut wb, &mut host, ticket);
        assert_eq!((came(&wb, &first, &runtime), wb.node("camera_measurement").unwrap().run.as_deref()), (None, Some("camera_measurement#1")));
        let camera = acquired(&runtime, FRAMES, 1);
        drop(started);
        assert_eq!(came(&wb, &first, &runtime), None, "the occupancy is yet to be told of it");
        round_of(&mut wb, "occupancy", runtime.whole(FRAMES, camera.id()), &mut host);
        // So whoever asks now is answered by that run too: it is of all there is.
        for due in [&first, &due(&wb, "occupancy", &runtime)] { assert_eq!(came(&wb, due, &runtime), Some(Ok("occupancy#1".into()))); }
        runtime.seal(&camera, json!({})).unwrap();
        for run in ["occupancy#1", "camera_measurement#1"] { event(&mut wb, Event::RunFinished { run: run.into(), outcome: "completed".into(), error: None, generation: None }, &mut host); }
        for due in [&first, &due(&wb, "occupancy", &runtime)] { assert_eq!(came(&wb, due, &runtime), Some(Ok("occupancy#1".into()))); }
        // The next run of the camera comes to nothing: that is said once it is known to be over, with why.
        let ticket = ask_camera(&mut wb, &mut host);
        let next = due(&wb, "occupancy", &runtime);
        let started = begun(&mut wb, &mut host, ticket);
        runtime.seal(&acquired(&runtime, FRAMES, 0), json!({})).unwrap();
        drop(started);
        assert_eq!((came(&wb, &first, &runtime), came(&wb, &next, &runtime)), (Some(Ok("occupancy#1".into())), None));
        event(&mut wb, Event::RunFinished { run: "camera_measurement#2".into(), outcome: "failed".into(), error: Some(json!({"message": "unplugged"})), generation: None }, &mut host);
        let nothing = |why: &str| Some(Err(format!("No run of occupancy came: {why}")));
        assert_eq!(came(&wb, &next, &runtime), nothing(&format!("nothing newer came of {FRAMES}: unplugged")));
        // It is stopped before it is told of the one after.
        let ticket = ask_camera(&mut wb, &mut host);
        let last = due(&wb, "occupancy", &runtime);
        drop(begun(&mut wb, &mut host, ticket));
        acquired(&runtime, FRAMES, 1);
        assert_eq!(came(&wb, &last, &runtime), None);
        apply(&mut wb, &mut host, "stop_node", json!({"node": "occupancy"})).unwrap();
        assert_eq!(came(&wb, &last, &runtime), nothing("occupancy was stopped before it began"));
        // At rest, the last run it had is the one; one that is named is, whichever it was.
        assert_eq!(came(&wb, &due(&wb, "occupancy", &runtime), &runtime), Some(Ok("occupancy#1".into())));
        let named = |node: &str, run: &str| wb.due(node, Some(run), &runtime, &known(&wb));
        assert_eq!(came(&wb, &named("camera_measurement", "camera_measurement#1").ok().unwrap(), &runtime), Some(Ok("camera_measurement#1".into())));
        assert_eq!(named("occupancy", "camera_measurement#1").err().unwrap(), "No run \"camera_measurement#1\" of occupancy in this session (list_runs names them)");
    }

    /// Of a Start that was accepted, the run it comes to is the one waited for, or why it came to none: not the run before it.
    /// Of a scan under way, more shots are to come between its points as well.
    #[test]
    fn a_start_is_waited_for_by_the_run_it_comes_to() {
        const FRAMES: &str = "@logic/camera_measurement/frames";
        let (_root, mut wb, _calls, mut host) = rig("wait-start", catalog());
        let runtime = Runtime::new();
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        add_open_node(&mut wb, &mut host, json!({"type_id": "seamless_scan", "values": {"acquisition_logic": "camera_measurement"}, "source_signal": FRAMES}));
        apply(&mut wb, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        let over = |wb: &mut Workbench, host: &mut FakeHost, run: &str| event(wb, Event::RunFinished { run: run.into(), outcome: "completed".into(), error: None, generation: None }, host);
        over(&mut wb, &mut host, "camera_measurement#1");
        let camera = |wb: &Workbench| due(wb, "camera_measurement", &runtime);
        assert_eq!(came(&wb, &camera(&wb), &runtime), Some(Ok("camera_measurement#1".into())));
        for (refused, why) in [(true, "not now"), (false, "camera_measurement was stopped before it began")] {
            wb.apply("start_node", &json!({"node": "camera_measurement"}), &Origin::Operator, 1, &mut host);
            let (ticket, asked) = (wb.node("camera_measurement").unwrap().preparing.unwrap(), camera(&wb));
            assert_eq!(came(&wb, &asked, &runtime), None);
            if refused { event(&mut wb, Event::Answered { ticket, result: Err("not now".into()) }, &mut host); }
                else { apply(&mut wb, &mut host, "stop_node", json!({"node": "camera_measurement"})).unwrap(); }
            assert_eq!(came(&wb, &asked, &runtime), Some(Err(format!("No run of camera_measurement came: {why}"))));
        }
        wb.apply("start_node", &json!({"node": "camera_measurement"}), &Origin::Operator, 1, &mut host);
        let asked = camera(&wb);
        assert_eq!(wb.to_begin(), [FRAMES.into()]);
        settle(&mut wb, &mut host);
        assert_eq!((came(&wb, &asked, &runtime), wb.to_begin(), wb.to_come()), (Some(Ok("camera_measurement#2".into())), vec![], vec![FRAMES.into()]));
        over(&mut wb, &mut host, "camera_measurement#2");
        assert!(wb.to_come().is_empty());
        apply(&mut wb, &mut host, "start_node", json!({"node": "seamless_scan"})).unwrap();
        assert!(wb.to_begin().is_empty() && wb.to_come().contains(&FRAMES.into()), "its camera is begun again at each point");
        over(&mut wb, &mut host, "seamless_scan#1");
        assert!(wb.to_come().is_empty());
    }

    /// So are a device change, a board and a recipe.
    #[test]
    fn a_client_is_told_how_its_devices_and_its_board_came_out() {
        let (_root, mut wb, _calls, mut host) = rig("outcomes-devices", catalog());
        // A device change: once every device it opens or closes has, or why one did not.
        let exposure = |seconds: f64| json!({"device": "mot_camera", "parameters": {"exposure_seconds": seconds}});
        let reopened = |wb: &mut Workbench, host: &mut FakeHost, result: Result<(), &str>| {
            event(wb, Event::Closed { instance: "mot_camera".into(), error: None }, host);
            event(wb, match result {
                Ok(()) => Event::Opened { instance: "mot_camera".into(), working_point: json!({}) },
                Err(error) => Event::Failed { instance: "mot_camera".into(), error: error.into() },
            }, host);
        };
        apply(&mut wb, &mut host, "edit_device", exposure(0.07)).unwrap();
        assert_eq!(client(&mut wb, &mut host, "apply_devices", json!({}), 11), None);
        reopened(&mut wb, &mut host, Ok(()));
        assert_eq!(told(&mut wb, 11), Some(Ok(json!({"report": "device changes applied · 2 devices loaded", "devices": {"mot_camera": "open", "sequencer": "open"}}))));
        apply(&mut wb, &mut host, "edit_device", exposure(0.08)).unwrap();
        assert_eq!(client(&mut wb, &mut host, "apply_devices", json!({}), 12), None);
        reopened(&mut wb, &mut host, Err("no camera answers"));
        assert_eq!(told(&mut wb, 12), Some(Err("device changes applied · 1 device loaded · 1 failed -- mot_camera: no camera answers".into())));
        // Another device's failure is not this one's.
        assert_eq!(client(&mut wb, &mut host, "close_device", json!({"device": "sequencer"}), 13), None);
        event(&mut wb, Event::Closed { instance: "sequencer".into(), error: None }, &mut host);
        assert_eq!(told(&mut wb, 13).unwrap().unwrap()["devices"], json!({"mot_camera": "failed", "sequencer": "draft"}));
        // A board: once it is there and its drafts are checked, with what keeps each from starting.
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        let layout = apply(&mut wb, &mut host, "save_layout", json!({"path": "one.layout.json"})).unwrap();
        assert_eq!(client(&mut wb, &mut host, "load_layout", json!({"path": layout["path"]}), 14), None, "its node's plugin is still to open");
        // Written to another file meanwhile, it is the same board.
        apply(&mut wb, &mut host, "save_layout", json!({"path": "two.layout.json"})).unwrap();
        event(&mut wb, Event::Opened { instance: node_instance("camera_measurement"), working_point: Value::Null }, &mut host);
        let loaded = told(&mut wb, 14).unwrap().unwrap();
        assert_eq!(loaded, json!({"notes": [], "issues": {"camera_measurement": ["Camera measurement needs a camera.adapter and this apparatus has none open"]}}));
        assert_eq!(client(&mut wb, &mut host, "clear_board", json!({}), 15), Some(Ok(json!({"issues": {}}))));
        // One that another takes the place of is told so, be both of the same file.
        assert_eq!(client(&mut wb, &mut host, "load_layout", json!({"path": layout["path"]}), 16), None);
        wb.apply("load_layout", &json!({"path": layout["path"]}), &Origin::Remote("ai".into()), 17, &mut host);
        settle(&mut wb, &mut host);
        assert_eq!(wb.take_replies(), [(16, Err("another board has taken its place".to_owned()))]);
        event(&mut wb, Event::Opened { instance: node_instance("camera_measurement"), working_point: Value::Null }, &mut host);
        assert!(told(&mut wb, 17).unwrap().is_ok() && !wb.owes());
    }

    /// A run started with what a region set does not make it the node's own: the region,
    /// moved, is asked about the node's value from before any region wrote it, and removed
    /// (or its panel closed), gives that back. The lab's 2x1 ROI from a trembling click
    /// stood after its Area was deleted because the run start had dropped the value kept.
    #[test]
    fn a_started_run_leaves_what_a_region_gives_back() {
        let mut catalog = catalog();
        for item in catalog["types"].as_array_mut().unwrap().iter_mut().filter(|item| item["type_id"] == "camera_measurement") {
            item["node"]["selection_mappings"] = json!([{"plot_kind": "image", "selector_kind": "area", "draft_fields": ["frames_per_cycle"]}]);
        }
        let (_root, mut workbench, calls, mut host) = rig("audit-region", catalog);
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        let panel = host.add_panel("", "@logic/camera_measurement/frames", "image", 1, json!({})).unwrap();
        workbench.panel_added(&panel);
        let select = |wb: &mut Workbench, coordinate: Option<u32>| wb.panel_selection(&panel, "@logic/camera_measurement/frames",
            coordinate.map(|coordinate| json!({"plot_kind": "image", "selector_kind": "area", "coordinate": coordinate})).as_ref(), &json!({}));
        let frames = |wb: &Workbench| wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"].clone();
        select(&mut workbench, Some(1));
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "selection_patch"), result: Ok(json!({"frames_per_cycle": 3})) }, &mut host);
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        assert_eq!(frames(&workbench), 3, "the run starts with what the region set");
        select(&mut workbench, Some(2));
        assert_eq!(calls.borrow().2.iter().rev().find(|(query, ..)| query == "selection_patch").unwrap().2["draft"]["frames_per_cycle"], 1,
                   "asked about the node's own value, not the run's");
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "selection_patch"), result: Ok(json!({"frames_per_cycle": 4})) }, &mut host);
        assert_eq!(frames(&workbench), 4);
        select(&mut workbench, None);
        assert_eq!(frames(&workbench), 1, "removing the region gives back the node's own value");
        select(&mut workbench, Some(3));
        event(&mut workbench, Event::Answered { ticket: asked(&calls, "selection_patch"), result: Ok(json!({"frames_per_cycle": 5})) }, &mut host);
        workbench.panel_closed(&panel);
        assert_eq!(frames(&workbench), 1, "closing the region's panel gives it back too");
    }

    /// A region narrows the draft it was drawn over: moved, its producer is asked about
    /// the field as it held before the region set it, and removed, it gives that back.
    #[test]
    fn a_moved_region_is_asked_about_the_draft_it_was_drawn_over() {
        let mut catalog = catalog();
        catalog["types"][2]["node"]["selection_mappings"] = json!([{"plot_kind": "image", "selector_kind": "area", "draft_fields": ["frames_per_cycle"]}]);
        let (_root, mut wb, calls, mut host) = rig("region-base", catalog);
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        let select = |wb: &mut Workbench, coordinate| { wb.panel_selection("p", "@logic/camera_measurement/frames",
            Some(&json!({"plot_kind": "image", "selector_kind": "area", "coordinate": coordinate})), &json!({})); };
        let asked_draft = |calls: &Rc<RefCell<Calls>>| calls.borrow().2.iter().rev().find(|(query, ..)| query == "selection_patch").unwrap().2["draft"].clone();
        select(&mut wb, 1);
        wb.on_event(Event::Answered { ticket: asked(&calls, "selection_patch"), result: Ok(json!({"frames_per_cycle": 3})) }, &mut host);
        assert_eq!(wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"], 3);
        select(&mut wb, 2);
        assert_eq!(asked_draft(&calls)["frames_per_cycle"], 1, "asked about its own last write");
        wb.on_event(Event::Answered { ticket: asked(&calls, "selection_patch"), result: Ok(json!({"frames_per_cycle": 4})) }, &mut host);
        assert_eq!(wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"], 4);
        wb.panel_selection("p", "@logic/camera_measurement/frames", None, &json!({}));
        assert_eq!(wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"], 1);
    }

    /// v2 `_commit_logic_draft`: an edit of a field a region set makes it the operator's --
    /// the region, moved, is asked about the edit, and removed, leaves it.
    #[test]
    fn an_edit_takes_what_a_region_set() {
        let mut catalog = catalog();
        catalog["types"][2]["node"]["selection_mappings"] = json!([{"plot_kind": "image", "selector_kind": "area", "draft_fields": ["frames_per_cycle"]}]);
        let (_root, mut wb, calls, mut host) = rig("region-edit", catalog);
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        let select = |wb: &mut Workbench, coordinate| { wb.panel_selection("p", "@logic/camera_measurement/frames",
            Some(&json!({"plot_kind": "image", "selector_kind": "area", "coordinate": coordinate})), &json!({})); };
        select(&mut wb, 1);
        wb.on_event(Event::Answered { ticket: asked(&calls, "selection_patch"), result: Ok(json!({"frames_per_cycle": 3})) }, &mut host);
        apply(&mut wb, &mut host, "edit_node", json!({"node": "camera_measurement", "values": {"frames_per_cycle": 5}})).unwrap();
        select(&mut wb, 2);
        assert_eq!(calls.borrow().2.iter().rev().find(|(query, ..)| query == "selection_patch").unwrap().2["draft"]["frames_per_cycle"], 5);
        wb.panel_selection("p", "@logic/camera_measurement/frames", None, &json!({}));
        assert_eq!(wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"], 5);
    }

    /// v2 lab_run_recipe: followers are standing processors, each once, apart from the entry node.
    #[test]
    fn a_recipe_follows_with_processors_only() {
        let root = scratch("audit-recipe");
        let (mut workbench, _calls) = workbench(&root);
        let mut host = FakeHost::default();
        std::fs::create_dir_all(root.join("recipes")).unwrap();
        let bundled = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("recipes");
        let text = std::fs::read_to_string(bundled.join("trap_lifetime.recipe.json")).unwrap()
            .replace(r#""followers": ["occupancy", "frame_survival"]"#, r#""followers": ["camera_measurement"]"#);
        std::fs::write(root.join("recipes/trap_lifetime.recipe.json"), text).unwrap();
        std::fs::copy(bundled.join("trap_lifetime.layout.json"), root.join("recipes/trap_lifetime.layout.json")).unwrap();
        let parameters = json!({"camera": "c", "sequencer": "s", "pulse_path": "p.json", "calibrations": [], "scan_plan": "{}", "panel_semantic": {}});
        assert_eq!(apply(&mut workbench, &mut host, "run_recipe", json!({"name": "trap_lifetime", "parameters": parameters})).unwrap_err(),
                   "Recipe followers must be standing processors, not device executions");
    }
    fn acquisition_pair(checking: bool) -> (Workbench, Rc<RefCell<Calls>>, FakeHost) {
        let mut catalog = catalog();
        if checking { catalog["types"][2]["node"]["queries"] = json!(["admit"]); }
        let (_root, mut wb, calls, mut host) = rig("audit-isolated", catalog);
        add_open_node(&mut wb, &mut host, json!({"type_id":"camera_measurement"}));
        add_open_node(&mut wb, &mut host, json!({"type_id":"seamless_scan", "values":{"acquisition_logic":"camera_measurement"},"source_signal":"@logic/camera_measurement/frames"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"seamless_scan"})).unwrap();
        event(&mut wb,Event::RunStarted{run:"seamless_scan#1".into()},&mut host);
        event(&mut wb,Event::RunAcquire{run:"seamless_scan#1".into(),ticket:55,node:"camera_measurement".into(),completion:"ready".into()},&mut host);
        (wb,calls,host)
    }
    #[test]
    fn parent_stop_and_checking_acquisition() {
        let (mut wb,calls,mut host)=acquisition_pair(true);
        assert!(wb.node("camera_measurement").unwrap().start_after_check.is_some());
        apply(&mut wb,&mut host,"stop_node",json!({"node":"seamless_scan"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"seamless_scan#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        let ticket=asked(&calls,"admit");
        event(&mut wb,Event::Answered{ticket,result:Ok(json!([]))},&mut host);
        assert!(!calls.borrow().1.iter().any(|run|run.node_id=="camera_measurement"));
    }
    /// Every run a Stop ends is told so before anything one of them waits for is taken from it: from a node's own
    /// Stop as from the Stop of everything, whichever node stands first.
    #[test]
    fn a_run_is_told_its_stop_before_it_is_refused_anything() {
        for everything in [false, true] {
            let (mut wb,calls,mut host)=acquisition_pair(false);
            if everything { wb.stop_all(&mut host); } else { apply(&mut wb,&mut host,"stop_node",json!({"node":"seamless_scan"})).unwrap(); }
            let calls=calls.borrow();
            let first=|call:&str|calls.0.iter().position(|made|made==call).unwrap_or_else(||panic!("{call}: {:?}",calls.0));
            let refused=first("acquired seamless_scan#1 55 false");
            assert!(first("stop seamless_scan#1")<refused&&first("stop camera_measurement#1")<refused,"{:?}",calls.0);
        }
    }
    #[test]
    fn child_stop_during_checking() {
        let (mut wb,calls,mut host)=acquisition_pair(true);
        apply(&mut wb,&mut host,"stop_node",json!({"node":"camera_measurement"})).unwrap();
        assert_eq!(count(&calls,"acquired seamless_scan#1 55 false"),1);
        let name=&wb.node("camera_measurement").unwrap().name;
        assert_eq!(snapshot_reply(&calls,"seamless_scan#1",55),Some(Err(format!("{name} did not start: the operator pressed Stop"))),"the scan is told whose start came to nothing");
    }
    #[test]
    fn ready_is_not_terminal() {
        let (mut wb,calls,mut host)=acquisition_pair(false);
        event(&mut wb,Event::RunFinished{run:"camera_measurement#1".into(),outcome:"completed".into(),error:None,generation:None},&mut host);
        assert_eq!(count(&calls,"acquired seamless_scan#1 55 true"),0); assert_eq!(count(&calls,"acquired seamless_scan#1 55 false"),1);
    }
    #[test]
    fn acquisition_completion_contract() {
        let (mut wb,calls,mut host)=acquisition_pair(false);
        event(&mut wb,Event::RunAcquire{run:"seamless_scan#1".into(),ticket:56,node:"camera_measurement".into(),completion:"banana".into()},&mut host);
        assert_eq!(count(&calls,"acquired seamless_scan#1 56 false"),1); assert!(wb.node("camera_measurement").unwrap().pending.is_none());
    }
    #[test]
    fn unicode_names() {
        assert_eq!(crate::logic::name_key("Ა"), crate::logic::name_key("ა"));
        assert_eq!(crate::logic::name_key("Straße"), crate::logic::name_key("STRASSE"));
        assert!(crate::logic::name_problem("Ｃamera","new",[("old","Camera")]).is_some()); assert!(crate::logic::name_problem("Cam\u{200b}era","new",[]).is_some()); assert!(crate::logic::name_problem("Ｓｉｇｎａｌｓ","new",[]).is_some());
    }

    #[test]
    fn role_apply_refreshes_editor() {
        let mut catalog=catalog();
        catalog["types"][4]["node"]["queries"]=json!(["editor_facts"]);
        let (_root,mut wb,calls,mut host)=rig("audit-role",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan"}));
        event(&mut wb,Event::Answered{ticket:asked(&calls,"editor_facts"),result:Ok(json!({}))},&mut host);
        let before=calls.borrow().2.iter().filter(|(name, ..)|name=="editor_facts").count();
        apply(&mut wb,&mut host,"edit_device",json!({"device":"mot_camera","role":"Imaging camera"})).unwrap();
        apply(&mut wb,&mut host,"apply_devices",json!({})).unwrap();
        let after=calls.borrow().2.iter().filter(|(name, ..)|name=="editor_facts").count();
        assert_eq!(wb.device_role("mot_camera"),"Imaging camera"); assert!(after>before);
    }
    #[test]
    fn frozen_outputs() {
        let mut catalog=catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id":"dynamic","kind":"node","parameters":[{"name":"output","type":"str","default":"old"}],
            "node":{"node_kind":"processor","inputs":[{"name":"signal","delivery":"exact"}],"outputs":[],"queries":["declare_outputs"]}}));
        let (_root,mut wb,calls,mut host)=rig("audit-frozen-outputs",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        host.signals.push(SignalInfo{name:"@logic/camera_measurement/frames".into(),owner:"camera_measurement".into(),generation:"g1".into(),published:true,sealed:false,shape:"".into()});
        add_open_node(&mut wb,&mut host,json!({"type_id":"dynamic","source_signal":"@logic/camera_measurement/frames"}));
        event(&mut wb,Event::Answered{ticket:asked(&calls,"declare_outputs"),result:Ok(json!([{"name":"old"}]))},&mut host);
        apply(&mut wb,&mut host,"start_node",json!({"node":"dynamic"})).unwrap();
        assert_eq!(round(&mut wb,"dynamic",&mut host),"dynamic#1");
        apply(&mut wb,&mut host,"edit_node",json!({"node":"dynamic","values":{"output":"new"}})).unwrap();
        event(&mut wb,Event::Answered{ticket:asked(&calls,"declare_outputs"),result:Ok(json!([{"name":"new"}]))},&mut host);
        event(&mut wb,Event::RunFinished{run:"dynamic#1".into(),outcome:"completed".into(),error:None,generation:None},&mut host);
        assert_eq!(round(&mut wb,"dynamic",&mut host),"dynamic#2");
        let frozen=&wb.run("dynamic#2").unwrap().frozen;
        assert_eq!(frozen.values["output"],"old"); assert_eq!(frozen.outputs.keys().collect::<Vec<_>>(),["old"]);
        assert_eq!(count(&calls,"follow dynamic @logic/camera_measurement/frames"),1,"an edit gives no order");
    }

    #[test]
    fn late_ready_after_stop() {
        let (mut wb,calls,mut host)=acquisition_pair(false);
        apply(&mut wb,&mut host,"stop_node",json!({"node":"camera_measurement"})).unwrap();
        event(&mut wb,Event::RunReady{run:"camera_measurement#1".into()},&mut host);
        assert_eq!(wb.run("camera_measurement#1").unwrap().state,"stopping"); assert_eq!(count(&calls,"acquired seamless_scan#1 55 true"),0);
    }
    #[test]
    fn parent_stops_only_its_child_run() {
        let mut catalog=catalog();catalog["types"][4]["node"]["node_kind"]=json!("measurement");
        let (_root,mut wb,_calls,mut host)=rig("audit-owned-child",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan","values":{"acquisition_logic":"camera_measurement"},"source_signal":"@logic/camera_measurement/frames"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"seamless_scan"})).unwrap();
        event(&mut wb,Event::RunStarted{run:"seamless_scan#1".into()},&mut host);
        event(&mut wb,Event::RunAcquire{run:"seamless_scan#1".into(),ticket:77,node:"camera_measurement".into(),completion:"ready".into()},&mut host);
        event(&mut wb,Event::RunReady{run:"camera_measurement#1".into()},&mut host);
        apply(&mut wb,&mut host,"start_node",json!({"node":"camera_measurement"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"camera_measurement#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        event(&mut wb,Event::RunStarted{run:"camera_measurement#2".into()},&mut host);
        event(&mut wb,Event::RunFinished{run:"seamless_scan#1".into(),outcome:"completed".into(),error:None,generation:None},&mut host);
        assert_eq!(wb.run("camera_measurement#2").unwrap().state,"running");
    }

    #[test]
    fn old_reply_cannot_replace_new_refresh() {
        let mut catalog=catalog();catalog["types"][4]["node"]["queries"]=json!(["editor_facts"]);
        let (_root,mut wb,calls,mut host)=rig("audit-refresh-reply",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan"}));
        let old=asked(&calls,"editor_facts");
        apply(&mut wb,&mut host,"check_node",json!({"node":"seamless_scan"})).unwrap();
        assert_eq!(asked(&calls,"editor_facts"),old,"the Check waits for the question in flight");
        // The question asked before the Check is no answer to it: drawn as the newest meanwhile, it is
        // still being checked, and the Check's own is asked then.
        event(&mut wb,Event::Answered{ticket:old,result:Ok(json!({"marker":"old"}))},&mut host);
        let fresh=asked(&calls,"editor_facts");assert_ne!(old,fresh);
        assert_eq!(wb.node_row(wb.node("seamless_scan").unwrap(),&[],&FakeHost::default())["form"]["editor_facts_pending"],true);
        event(&mut wb,Event::Answered{ticket:fresh,result:Ok(json!({"marker":"fresh"}))},&mut host);
        assert_eq!(wb.node_row(wb.node("seamless_scan").unwrap(),&[],&FakeHost::default())["form"]["editor_facts"]["marker"],"fresh");
    }
    #[test]
    fn a_row_says_while_its_editor_model_is_of_an_older_draft() {
        let mut catalog=catalog();catalog["types"][4]["node"]["queries"]=json!(["editor_facts"]);
        let (_root,mut wb,calls,mut host)=rig("editor-facts-pending",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan"}));
        let first=asked(&calls,"editor_facts");
        event(&mut wb,Event::Answered{ticket:first,result:Ok(json!({"marker":"first"}))},&mut host);
        let row=|wb:&Workbench|wb.node_row(wb.node("seamless_scan").unwrap(),&[],&FakeHost::default());
        assert_eq!(row(&wb)["form"]["editor_facts_pending"],false);
        apply(&mut wb,&mut host,"edit_node",json!({"node":"seamless_scan","values":{"acquisition_logic":"camera_measurement"}})).unwrap();
        assert_eq!((&row(&wb)["form"]["editor_facts_pending"],&row(&wb)["form"]["editor_facts"]["marker"]),(&json!(true),&json!("first")));
        let second=asked(&calls,"editor_facts");
        event(&mut wb,Event::Answered{ticket:second,result:Ok(json!({"marker":"second"}))},&mut host);
        assert_eq!((&row(&wb)["form"]["editor_facts_pending"],&row(&wb)["form"]["editor_facts"]["marker"]),(&json!(false),&json!("second")));
    }
    #[test]
    fn old_reply_cannot_touch_recreated_node() {
        let mut catalog=catalog();catalog["types"][4]["node"]["queries"]=json!(["editor_facts"]);
        let (_root,mut wb,calls,mut host)=rig("audit-recreate-reply",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan"}));
        let old=asked(&calls,"editor_facts");
        apply(&mut wb,&mut host,"remove_node",json!({"node":"seamless_scan"})).unwrap();
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan"}));
        let fresh=asked(&calls,"editor_facts");
        event(&mut wb,Event::Answered{ticket:fresh,result:Ok(json!({"marker":"fresh"}))},&mut host);
        event(&mut wb,Event::Answered{ticket:old,result:Ok(json!({"marker":"old"}))},&mut host);
        assert_eq!(wb.node_row(wb.node("seamless_scan").unwrap(),&[],&FakeHost::default())["form"]["editor_facts"]["marker"],"fresh");
    }

    /// The rig with a node `lanes` open on it: a measurement on the rig's sequencer, an output
    /// `frames`, the draft queries `queries`.
    fn lanes_rig(name: &str, queries: Value) -> (std::path::PathBuf, Workbench, Rc<RefCell<Calls>>, FakeHost) {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "lanes", "kind": "node", "label": "Lanes",
            "parameters": [{"name": "plan", "type": "text", "label": "Plan", "default": ""}],
            "node": {"node_kind": "measurement", "outputs": [{"name": "frames"}], "queries": queries,
                     "devices": [{"capability": "sequencer.streamer", "argument": "sequencer", "protected_fields": []}]}}));
        let (root, mut wb, calls, mut host) = rig(name, catalog);
        add_open_node(&mut wb, &mut host, json!({"type_id": "lanes"}));
        (root, wb, calls, host)
    }

    /// The sequencer's trigger lanes as the board states them: one, `frames` a shot.
    fn trigger_lanes(frames: u64) -> Value { json!({"trigger_lanes": [{"lane": "ch11", "port": "emCCD", "label": "emCCD", "frames": frames}]}) }

    /// Each kind of question `lanes` asks: three draft queries and its output's frames.
    const LANES: [&str; 4] = ["resolve_field_choices", "resolve_defaults", "editor_facts", "describe_output_frames"];

    /// The board's facts change twenty times while the node's questions are in flight (each point of a
    /// scan of the pulse's bracket repeat retriggers it): its plugin holds no more of them than it has
    /// kinds, each is asked once more when it lands, and that once with the last facts.
    #[test]
    fn twenty_bench_changes_ask_each_kind_once_more_with_the_last_facts() {
        let (_root, mut wb, calls, mut host) = lanes_rig("bench-storm", json!(LANES));
        // What its plugin holds: the questions sent to the node less those it answered.
        let sent = |calls: &Rc<RefCell<Calls>>| calls.borrow().0.iter().filter(|line| line.starts_with("query node/lanes ")).count();
        let answered = std::cell::Cell::new(0);
        let told = |calls: &Rc<RefCell<Calls>>, kind: &str| calls.borrow().2.iter().filter(|(query, ..)| query == kind).map(|(_, _, facts)| facts.clone()).collect::<Vec<_>>();
        assert_eq!(sent(&calls), LANES.len());
        for frames in 1..=20 {
            event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(frames) }, &mut host);
            assert!(sent(&calls) - answered.get() <= LANES.len(), "{} held", sent(&calls) - answered.get());
        }
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| { answered.set(answered.get() + 1); Ok(json!({})) }); }
        for kind in LANES {
            let facts = told(&calls, kind);
            assert_eq!(facts.len(), 2, "{kind}: asked once, then once more");
            assert_eq!(facts[1]["devices"]["sequencer"]["facts"], trigger_lanes(20), "{kind}: with the last facts");
        }
        assert_eq!(sent(&calls), answered.get(), "each question sent is answered");
        let node = wb.node("lanes").unwrap();
        let admission = wb.admission(node, None, &FakeHost::default());
        assert!(admission.issues.is_empty() && !admission.waits(), "{:?}", admission.issues);
        assert_eq!(wb.node_row(node, &[], &FakeHost::default())["form"]["editor_facts_pending"], false);
    }

    /// The plugin refuses the editor's question (`refused`: its queue is full): that is no answer.
    /// The editor keeps the model it last drew, says no error and that it is updating; the question
    /// is asked again once the plugin answers a query of the node.
    #[test]
    fn a_refused_editor_question_keeps_the_model_it_had() {
        let (_root, mut wb, calls, mut host) = lanes_rig("refused-editor", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({"marker": "first"}))); }
        let row = |wb: &Workbench| wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default());
        assert_eq!((&row(&wb)["form"]["editor_facts"]["marker"], &row(&wb)["form"]["editor_facts_pending"]), (&json!("first"), &json!(false)));
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(3) }, &mut host);
        let refused = asked(&calls, "editor_facts");
        event(&mut wb, Event::Unanswered { ticket: refused, error: "PluginError: node/lanes already has 64 queued calls".into() }, &mut host);
        let shown = row(&wb);
        assert_eq!((&shown["form"]["editor_facts"]["marker"], &shown["form"]["editor_facts_error"], &shown["form"]["editor_facts_pending"]),
                   (&json!("first"), &Value::Null, &json!(true)));
        assert!(!shown["issues"].to_string().contains("queued calls"), "{}", shown["issues"]);
        assert_eq!(asked(&calls, "editor_facts"), refused, "not asked again until the plugin answers");
        // Another of its questions is answered: the plugin's queue moves, and the editor's goes again.
        event(&mut wb, Event::Answered { ticket: asked(&calls, "resolve_defaults"), result: Ok(json!({})) }, &mut host);
        let again = asked(&calls, "editor_facts");
        assert_ne!(again, refused);
        let facts = calls.borrow().2.iter().find(|(_, ticket, _)| *ticket == again).unwrap().2.clone();
        assert_eq!(facts["devices"]["sequencer"]["facts"], trigger_lanes(3));
        event(&mut wb, Event::Answered { ticket: again, result: Ok(json!({"marker": "second"})) }, &mut host);
        assert_eq!((&row(&wb)["form"]["editor_facts"]["marker"], &row(&wb)["form"]["editor_facts_pending"]), (&json!("second"), &json!(false)));
    }

    /// A failure of the plugin's own code is its answer, as it was: the model goes and its error is
    /// said in its place. It is the editor's, and no issue of the draft; another query's is one.
    #[test]
    fn a_failure_of_the_plugins_code_is_its_answer() {
        let (_root, mut wb, calls, mut host) = lanes_rig("failed-editor", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({"marker": "first"}))); }
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(3) }, &mut host);
        event(&mut wb, Event::Answered { ticket: asked(&calls, "editor_facts"), result: Err("ValueError: the plan names no port".into()) }, &mut host);
        let row = wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default());
        assert_eq!((&row["form"]["editor_facts"], &row["form"]["editor_facts_error"], &row["form"]["editor_facts_pending"]),
                   (&Value::Null, &json!("ValueError: the plan names no port"), &json!(false)));
        event(&mut wb, Event::Answered { ticket: asked(&calls, "resolve_defaults"), result: Err("KeyError: 'period'".into()) }, &mut host);
        for kind in ["resolve_field_choices", "describe_output_frames"] { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        assert_eq!(wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default())["issues"], json!(["resolve_defaults: KeyError: 'period'"]));
    }

    /// The editor's model is only shown: an edit is checked, and a Start goes, while it is still being
    /// made of what the devices say. Who reads the node then is told that it is to come; a device read
    /// again does not make a model of this draft one to come.
    #[test]
    fn neither_a_check_nor_a_start_waits_for_the_editors_model() {
        let (_root, mut wb, calls, mut host) = lanes_rig("editor-later", json!(LANES));
        assert!(wb.editor_to_come("lanes"));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        assert!(!wb.editor_to_come("lanes"));
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(2) }, &mut host);
        assert!(!wb.editor_to_come("lanes"), "the model is this draft's");
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        apply(&mut wb, &mut host, "edit_node", json!({"node": "lanes", "values": {"plan": "x"}})).unwrap();
        for kind in LANES.iter().filter(|kind| **kind != "editor_facts") { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        let row = wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default());
        assert_eq!((&row["can_start"], &row["status"], &row["form"]["editor_facts_pending"]), (&json!(true), &json!("not started"), &json!(true)));
        apply(&mut wb, &mut host, "start_node", json!({"node": "lanes"})).unwrap();
        assert_eq!(calls.borrow().1.last().map(|run| run.run.as_str()), Some("lanes#1"));
        assert!(wb.editor_to_come("lanes"));
        event(&mut wb, Event::Failed { instance: node_instance("lanes"), error: "the plugin process exited".into() }, &mut host);
        assert!(!wb.editor_to_come("lanes"), "nothing comes of a plugin that is gone");
    }

    /// A change of the bench is a new check of the same draft, not a new draft: a Start or an edit
    /// carrying the revision the page read before it is not refused; one carrying a revision an
    /// edit has passed is.
    #[test]
    fn a_bench_change_keeps_the_draft_revision_an_edit_moves() {
        let (_root, mut wb, calls, mut host) = lanes_rig("bench-revision", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        let revision = wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default())["draft_revision"].as_u64().unwrap();
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(3) }, &mut host);
        assert_eq!(wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default())["draft_revision"], revision);
        let started = apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": revision})).unwrap();
        assert_eq!(started["phase"], "checking", "it waits for the new check");
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        assert_eq!(calls.borrow().1.last().unwrap().run, "lanes#1");
        apply(&mut wb, &mut host, "edit_node", json!({"node": "lanes", "values": {"plan": "x"}, "expected_draft_revision": revision})).unwrap();
        for action in ["start_node", "edit_node"] {
            let refused = apply(&mut wb, &mut host, action, json!({"node": "lanes", "values": {"plan": "y"}, "expected_draft_revision": revision}));
            assert!(refused.as_ref().unwrap_err().contains("changed (draft revision"), "{action}: {refused:?}");
        }
    }

    /// A bench change that tells a node nothing new asks it nothing: its answers stand for the new
    /// check. The operator's Check asks each again.
    #[test]
    fn a_bench_change_that_tells_a_node_nothing_new_asks_nothing() {
        let (_root, mut wb, calls, mut host) = lanes_rig("bench-same", json!(["resolve_field_choices", "resolve_defaults"]));
        for kind in ["resolve_field_choices", "resolve_defaults"] { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        let before = calls.borrow().2.len();
        // The camera's facts change twice; the node reads only the sequencer.
        for temperature in [20, 21] {
            event(&mut wb, Event::Facts { instance: "mot_camera".into(), facts: json!({"temperature": temperature}) }, &mut host);
        }
        assert_eq!(wb.node("lanes").unwrap().check, 2, "checked again at each change");
        assert_eq!(calls.borrow().2.len(), before, "asked nothing");
        let node = wb.node("lanes").unwrap();
        let admission = wb.admission(node, None, &FakeHost::default());
        assert!(admission.issues.is_empty() && !admission.waits(), "{:?}", admission.issues);
        apply(&mut wb, &mut host, "check_node", json!({"node": "lanes"})).unwrap();
        assert_eq!(calls.borrow().2.len(), before + 2, "the operator's Check asks each again");
    }

    /// The questions sent since `before`, by name.
    fn asked_since(calls: &Rc<RefCell<Calls>>, before: usize) -> Vec<String> { calls.borrow().2[before..].iter().map(|(query, ..)| query.clone()).collect() }

    /// The node's board changes: its one question is asked, and the plugin refuses it (its host has
    /// too many calls pending). Nothing of the node is in flight then; a Start asks it again, and
    /// goes once it is answered.
    #[test]
    fn a_refused_question_with_nothing_else_in_flight_is_asked_again_by_a_start() {
        let (_root, mut wb, calls, mut host) = lanes_rig("stranded", json!(["resolve_defaults"]));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "resolve_defaults", |_| Ok(json!({})));
        let revision = wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default())["draft_revision"].as_u64().unwrap();
        let before = calls.borrow().2.len();
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        assert_eq!(asked_since(&calls, before), ["resolve_defaults"]);
        let refused = asked(&calls, "resolve_defaults");
        event(&mut wb, Event::Unanswered { ticket: refused, error: "refused: the plugin has too many pending calls".into() }, &mut host);
        let started = apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": revision})).unwrap();
        assert_eq!(started["phase"], "checking");
        let again = asked(&calls, "resolve_defaults");
        assert_ne!(again, refused, "the Start asks it again");
        event(&mut wb, Event::Answered { ticket: again, result: Ok(json!({})) }, &mut host);
        assert_eq!(calls.borrow().1.last().map(|run| run.run.as_str()), Some("lanes#1"));
    }

    /// What the plugin refused is asked again once the node's plugin answers a query of it -- here
    /// an estimate: its queue moves.
    #[test]
    fn any_answer_of_the_nodes_plugin_asks_again_what_it_refused() {
        let mut queries = LANES.to_vec();
        queries.push("estimate_run");
        let (_root, mut wb, calls, mut host) = lanes_rig("resumed", json!(queries));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        event(&mut wb, Event::Facts { instance: "mot_camera".into(), facts: json!({"temperature": 21}) }, &mut host);
        let refused = asked(&calls, "editor_facts");
        event(&mut wb, Event::Unanswered { ticket: refused, error: "refused: the plugin has too many pending calls".into() }, &mut host);
        assert_eq!(asked(&calls, "editor_facts"), refused);
        wb.apply("estimate_node", &json!({"node": "lanes"}), &Origin::Operator, 9, &mut host);
        event(&mut wb, Event::Answered { ticket: asked(&calls, "estimate_run"), result: Ok(json!({"status": "ok"})) }, &mut host);
        assert_ne!(asked(&calls, "editor_facts"), refused);
    }

    /// A Start waits for a question the plugin refuses, asked again by the Start and refused again.
    /// The bench then goes back to what the standing answer was told: it stands, nothing is asked,
    /// and the Start goes.
    #[test]
    fn a_bench_change_that_brings_back_the_standing_answer_starts_a_waiting_start() {
        let (_root, mut wb, calls, mut host) = lanes_rig("restamped", json!(["resolve_defaults"]));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "resolve_defaults", |_| Ok(json!({})));
        let revision = wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default())["draft_revision"].as_u64().unwrap();
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        let refused = |wb: &mut Workbench, host: &mut FakeHost| event(wb, Event::Unanswered { ticket: asked(&calls, "resolve_defaults"),
            error: "refused: the plugin has too many pending calls".into() }, host);
        refused(&mut wb, &mut host);
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": revision})).unwrap()["phase"], "checking");
        refused(&mut wb, &mut host);
        let before = calls.borrow().2.len();
        // The board's facts go back to what the standing answer was told.
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: Value::Null }, &mut host);
        assert_eq!(asked_since(&calls, before), ["prepare_run"], "it stands: nothing is asked but the Start's preparation");
        assert_eq!(calls.borrow().1.last().map(|run| run.run.as_str()), Some("lanes#1"));
    }

    /// The node's questions in flight (their tickets).
    fn flights(wb: &Workbench, id: &str) -> Vec<u64> {
        wb.tickets.iter().filter_map(|(ticket, purpose)| matches!(purpose, crate::Ticket::Query { node, .. } if node == id).then_some(*ticket)).collect()
    }

    /// The board's facts change once per round trip (each point of a running scan): every answer
    /// lands after the next change. A Start waiting for its check goes on the answers asked since its
    /// click: one round trip.
    #[test]
    fn a_start_waiting_through_bench_changes_goes_within_one_round_trip() {
        let (_root, mut wb, calls, mut host) = lanes_rig("storm-start", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        let revision = wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default())["draft_revision"].as_u64().unwrap();
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        let started = apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": revision})).unwrap();
        assert_eq!(started["phase"], "checking");
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(2) }, &mut host);
        for ticket in flights(&wb, "lanes") { event(&mut wb, Event::Answered { ticket, result: Ok(json!({})) }, &mut host); }
        assert_eq!(calls.borrow().1.last().map(|run| run.run.as_str()), Some("lanes#1"), "the answers asked since its click carry it");
        assert!(flights(&wb, "lanes").len() <= LANES.len());
    }

    /// A running scan's own points change the board's facts once per round trip. The operator edits
    /// the draft and presses Restart: the row shows it waiting (Starting…, Stop still offered), and
    /// one round trip later the Restart is prepared and the run stopped for it.
    #[test]
    fn a_restart_while_the_scan_runs_shows_and_goes_within_one_round_trip() {
        let (_root, mut wb, calls, mut host) = lanes_rig("storm-restart", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        apply(&mut wb, &mut host, "start_node", json!({"node": "lanes"})).unwrap();
        event(&mut wb, Event::RunStarted { run: "lanes#1".into() }, &mut host);
        let edited = apply(&mut wb, &mut host, "edit_node", json!({"node": "lanes", "values": {"plan": "x"}})).unwrap();
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        let restarted = apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": edited["draft_revision"]})).unwrap();
        assert_eq!(restarted["phase"], "checking");
        let row = wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default());
        assert_eq!((&row["phase"], &row["can_stop"]), (&json!("waiting"), &json!(true)), "{}", row["status"]);
        assert!(row["status"].as_str().unwrap().ends_with("restarting once the draft is checked · edited"), "{}", row["status"]);
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(2) }, &mut host);
        for ticket in flights(&wb, "lanes") { event(&mut wb, Event::Answered { ticket, result: Ok(json!({})) }, &mut host); }
        assert_eq!(count(&calls, "stop lanes#1"), 1, "the run makes way for its Restart");
        assert_eq!(wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default())["phase"], "stopping");
    }

    /// A bench change is no boundary of the draft: the file it names is not read again, its row can
    /// start meanwhile, and its queries are told what was last read. One while an edit's read is in
    /// flight is asked when that read lands.
    #[test]
    fn a_bench_change_asks_with_the_files_last_read() {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "player", "kind": "node", "label": "Player",
            "parameters": [{"name": "pulse", "type": "str", "label": "Pulse", "default": ""}],
            "node": {"node_kind": "measurement", "outputs": [], "queries": ["resolve_defaults", "editor_facts"],
                     "devices": [{"capability": "sequencer.streamer", "argument": "sequencer", "protected_fields": []}],
                     "workspace_resources": [{"field": "pulse", "contract": "zlc.pulse/1", "directory": "pulses", "suffixes": [".json"], "argument": "description"}]}}));
        let (root, mut wb, calls, mut host) = rig("bench-files", catalog);
        for name in ["a.json", "b.json"] { std::fs::write(root.join("pulses").join(name), b"{}").unwrap(); }
        let reads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = reads.clone();
        wb.add_resource_resolver("zlc.pulse/", std::sync::Arc::new(move |path: &std::path::Path| {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(json!({"read": path}))
        }));
        let read = || reads.load(std::sync::atomic::Ordering::SeqCst);
        add_open_node(&mut wb, &mut host, json!({"type_id": "player", "values": {"pulse": "a.json"}}));
        for kind in ["resolve_defaults", "editor_facts"] { answer_asked(&mut wb, &mut host, &calls, "player", kind, |_| Ok(json!({}))); }
        assert_eq!(read(), 1);
        let row = |wb: &Workbench| wb.node_row(wb.node("player").unwrap(), &[], &FakeHost::default());
        let before = calls.borrow().2.len();
        wb.on_event(Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(2) }, &mut host);
        assert!(handed().0.is_empty(), "nothing is read");
        assert_eq!(row(&wb)["can_start"], true, "{}", row(&wb)["issues"]);
        assert_eq!(asked_since(&calls, before), ["resolve_defaults", "editor_facts"]);
        assert_eq!(calls.borrow().2.last().unwrap().2["resources"]["pulse"]["read"], json!(root.join("pulses").join("a.json")));
        for kind in ["resolve_defaults", "editor_facts"] { answer_asked(&mut wb, &mut host, &calls, "player", kind, |_| Ok(json!({}))); }
        // An edit reads the file again; a bench change meanwhile is asked when that read lands.
        wb.apply("edit_node", &json!({"node": "player", "values": {"pulse": "b.json"}}), &Origin::Operator, 5, &mut host);
        wb.on_event(Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(3) }, &mut host);
        let (works, _) = handed();
        assert_eq!(works.len(), 1, "the edit's read only");
        let before = calls.borrow().2.len();
        for (ticket, _, work) in works { wb.on_event(Event::Answered { ticket, result: work() }, &mut host); }
        assert_eq!(read(), 2);
        assert_eq!(asked_since(&calls, before), ["resolve_defaults", "editor_facts"]);
        let told = calls.borrow().2.last().unwrap().2.clone();
        assert_eq!((&told["resources"]["pulse"]["read"], &told["devices"]["sequencer"]["facts"]), (&json!(root.join("pulses").join("b.json")), &trigger_lanes(3)));
    }

    /// A region's question the plugin did not answer waits as a draft query's does: nothing is said,
    /// it is asked again once the node's plugin answers a query of it, and then sets the draft.
    #[test]
    fn a_regions_unanswered_question_is_asked_again() {
        let mut catalog = catalog();
        catalog["types"][2]["node"]["selection_mappings"] = json!([{"plot_kind": "image", "selector_kind": "area", "draft_fields": ["frames_per_cycle"]}]);
        catalog["types"][2]["node"]["queries"] = json!(["estimate_run"]);
        let (_root, mut wb, calls, mut host) = rig("region-unanswered", catalog);
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        wb.panel_selection("p", "@logic/camera_measurement/frames", Some(&json!({"plot_kind": "image", "selector_kind": "area"})), &json!({}));
        let refused = asked(&calls, "selection_patch");
        let said = wb.console_report.clone();
        event(&mut wb, Event::Unanswered { ticket: refused, error: "refused: node/camera_measurement already has 64 queued calls".into() }, &mut host);
        assert_eq!(wb.console_report, said, "no answer, nothing said");
        assert_eq!(asked(&calls, "selection_patch"), refused);
        wb.apply("estimate_node", &json!({"node": "camera_measurement"}), &Origin::Operator, 9, &mut host);
        event(&mut wb, Event::Answered { ticket: asked(&calls, "estimate_run"), result: Ok(json!({"status": "ok"})) }, &mut host);
        let again = asked(&calls, "selection_patch");
        assert_ne!(again, refused);
        event(&mut wb, Event::Answered { ticket: again, result: Ok(json!({"frames_per_cycle": 3})) }, &mut host);
        assert_eq!(wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"], 3);
    }

    /// The node's question of `kind` in flight, if any.
    fn flight_of(wb: &Workbench, id: &str, kind: &str) -> Option<u64> {
        wb.tickets.iter().find_map(|(ticket, purpose)| matches!(purpose, crate::Ticket::Query { node, name } if node == id && name == kind).then_some(*ticket))
    }

    /// What the question asked as `ticket` was told.
    fn told_to(calls: &Rc<RefCell<Calls>>, ticket: u64) -> Value { calls.borrow().2.iter().find(|(_, asked, _)| *asked == ticket).unwrap().2.clone() }

    /// The plugin admits any plan but `odd`.
    fn admit_plan(facts: &Value) -> Result<Value, String> { Ok(if facts["values"]["plan"] == "odd" { json!(["plan odd is not admitted"]) } else { json!([]) }) }

    /// A Start waits while a scan runs (the board's facts change at each point) and the node's defaults
    /// follow the board, so `admit` is asked again at each point. Its answer for point 1's defaults
    /// lands after point 2's: superseded, its issue does not refuse the Start, which goes once `admit`
    /// is answered for the defaults the draft now has.
    #[test]
    fn a_superseded_answers_issue_does_not_refuse_a_waiting_start() {
        let (_root, mut wb, calls, mut host) = lanes_rig("stale-issue", json!(["resolve_defaults", "admit"]));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "resolve_defaults", |_| Ok(json!({"plan": "even"})));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "admit", admit_plan);
        let revision = wb.node("lanes").unwrap().revision;
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": revision})).unwrap()["phase"], "checking");
        let defaults = flight_of(&wb, "lanes", "resolve_defaults").unwrap();
        event(&mut wb, Event::Answered { ticket: defaults, result: Ok(json!({"plan": "odd"})) }, &mut host);
        let admit_odd = flight_of(&wb, "lanes", "admit").unwrap();
        assert_eq!(told_to(&calls, admit_odd)["values"]["plan"], "odd");
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(2) }, &mut host);
        let defaults = flight_of(&wb, "lanes", "resolve_defaults").unwrap();
        event(&mut wb, Event::Answered { ticket: defaults, result: Ok(json!({"plan": "even"})) }, &mut host);
        event(&mut wb, Event::Answered { ticket: admit_odd, result: admit_plan(&told_to(&calls, admit_odd)) }, &mut host);
        let node = wb.node("lanes").unwrap();
        assert!(node.start_after_check.is_some() && node.error.is_none() && calls.borrow().1.is_empty(), "it still waits: {:?}", node.error);
        let current = flight_of(&wb, "lanes", "admit").unwrap();
        assert_eq!(told_to(&calls, current)["values"]["plan"], "even");
        event(&mut wb, Event::Answered { ticket: current, result: admit_plan(&told_to(&calls, current)) }, &mut host);
        let run = calls.borrow().1.last().cloned().expect("one click");
        assert_eq!((run.run.as_str(), &run.values["plan"]), ("lanes#1", &json!("even")));
    }

    /// The same order, the superseded `admit` clean: the Start does not go on an admission told
    /// other defaults than the draft now has, but on the one told them.
    #[test]
    fn a_waiting_start_goes_only_on_an_admit_told_the_defaults_it_freezes() {
        let (_root, mut wb, calls, mut host) = lanes_rig("stale-clean", json!(["resolve_defaults", "admit"]));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "resolve_defaults", |_| Ok(json!({"plan": "a"})));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "admit", admit_plan);
        let revision = wb.node("lanes").unwrap().revision;
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": revision})).unwrap()["phase"], "checking");
        let defaults = flight_of(&wb, "lanes", "resolve_defaults").unwrap();
        event(&mut wb, Event::Answered { ticket: defaults, result: Ok(json!({"plan": "b"})) }, &mut host);
        let admit_b = flight_of(&wb, "lanes", "admit").unwrap();
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(2) }, &mut host);
        let defaults = flight_of(&wb, "lanes", "resolve_defaults").unwrap();
        event(&mut wb, Event::Answered { ticket: defaults, result: Ok(json!({"plan": "c"})) }, &mut host);
        event(&mut wb, Event::Answered { ticket: admit_b, result: admit_plan(&told_to(&calls, admit_b)) }, &mut host);
        assert!(calls.borrow().1.is_empty(), "not on an admission told b");
        let current = flight_of(&wb, "lanes", "admit").unwrap();
        assert_eq!(told_to(&calls, current)["values"]["plan"], "c");
        event(&mut wb, Event::Answered { ticket: current, result: admit_plan(&told_to(&calls, current)) }, &mut host);
        assert_eq!(calls.borrow().1.last().map(|run| run.values["plan"].clone()), Some(json!("c")));
    }

    /// Defaults that follow the board change at each point of a scan, and `admit` is asked again
    /// within each check for them: a waiting Start still goes within a point or two.
    #[test]
    fn defaults_changing_at_each_point_do_not_starve_a_waiting_start() {
        let (_root, mut wb, calls, mut host) = lanes_rig("defaults-storm", json!(["resolve_defaults", "admit"]));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "resolve_defaults", |_| Ok(json!({"plan": "p0"})));
        answer_asked(&mut wb, &mut host, &calls, "lanes", "admit", |_| Ok(json!([])));
        let revision = wb.node("lanes").unwrap().revision;
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "lanes", "expected_draft_revision": revision})).unwrap()["phase"], "checking");
        let mut went = None;
        for point in 2..=12u64 {
            event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(point) }, &mut host);
            if let Some(ticket) = flight_of(&wb, "lanes", "resolve_defaults") { event(&mut wb, Event::Answered { ticket, result: Ok(json!({"plan": format!("p{point}")})) }, &mut host); }
            if let Some(ticket) = flight_of(&wb, "lanes", "admit") { event(&mut wb, Event::Answered { ticket, result: Ok(json!([])) }, &mut host); }
            if !calls.borrow().1.is_empty() { went = Some(point); break; }
        }
        assert!(went.is_some_and(|point| point <= 3), "{went:?}");
    }

    /// A question asked at one point lands a failure of the plugin's code while the next point's
    /// waits: the editor keeps the model it drew, being updated, no error shown; the next one's
    /// answer is what it then draws, a failure too.
    #[test]
    fn a_superseded_failure_does_not_replace_the_model_drawn() {
        let (_root, mut wb, calls, mut host) = lanes_rig("stale-failure", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({"marker": "first"}))); }
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        let stale = flight_of(&wb, "lanes", "editor_facts").unwrap();
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(2) }, &mut host);
        event(&mut wb, Event::Answered { ticket: stale, result: Err("RuntimeError: the board is between points".into()) }, &mut host);
        let row = |wb: &Workbench| wb.node_row(wb.node("lanes").unwrap(), &[], &FakeHost::default());
        let shown = row(&wb);
        assert_eq!((&shown["form"]["editor_facts"]["marker"], &shown["form"]["editor_facts_error"], &shown["form"]["editor_facts_pending"]), (&json!("first"), &Value::Null, &json!(true)));
        let fresh = flight_of(&wb, "lanes", "editor_facts").unwrap();
        assert_eq!(told_to(&calls, fresh)["devices"]["sequencer"]["facts"], trigger_lanes(2));
        event(&mut wb, Event::Answered { ticket: fresh, result: Err("RuntimeError: the plan names no port".into()) }, &mut host);
        let shown = row(&wb);
        assert_eq!((&shown["form"]["editor_facts"], &shown["form"]["editor_facts_error"], &shown["form"]["editor_facts_pending"]),
                   (&Value::Null, &json!("RuntimeError: the plan names no port"), &json!(false)));
    }

    /// A Start waits; the operator presses Check meanwhile (nothing asked before it is to stand).
    /// The answers asked before the Check land: the Start still waits, and goes on the Check's own.
    #[test]
    fn a_waiting_start_goes_on_the_answers_of_a_check_made_meanwhile() {
        let (_root, mut wb, calls, mut host) = lanes_rig("recheck", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        let before_check = flights(&wb, "lanes");
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "lanes"})).unwrap()["phase"], "checking");
        apply(&mut wb, &mut host, "check_node", json!({"node": "lanes"})).unwrap();
        for ticket in before_check { event(&mut wb, Event::Answered { ticket, result: Ok(json!({})) }, &mut host); }
        assert!(calls.borrow().1.is_empty(), "not on answers asked before the Check");
        assert_eq!(flights(&wb, "lanes").len(), LANES.len(), "the Check's own questions are asked");
        for ticket in flights(&wb, "lanes") { event(&mut wb, Event::Answered { ticket, result: Ok(json!({})) }, &mut host); }
        assert_eq!(calls.borrow().1.last().map(|run| run.run.as_str()), Some("lanes#1"));
    }

    /// Problem 4 as the operator met it: a running node whose draft names a file is edited and
    /// Restart pressed at once, while the edit's read of the file is in flight. Restart stays offered,
    /// the click waits, and once the read and the checks land the run makes way for one with the edit.
    #[test]
    fn a_restart_pressed_right_after_an_edit_goes_once_its_read_lands() {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "player", "kind": "node", "label": "Player",
            "parameters": [{"name": "pulse", "type": "str", "label": "Pulse", "default": ""}, {"name": "plan", "type": "text", "label": "Plan", "default": ""}],
            "node": {"node_kind": "measurement", "outputs": [], "queries": ["resolve_defaults", "editor_facts"],
                     "devices": [{"capability": "sequencer.streamer", "argument": "sequencer", "protected_fields": []}],
                     "workspace_resources": [{"field": "pulse", "contract": "zlc.pulse/1", "directory": "pulses", "suffixes": [".json"], "argument": "description"}]}}));
        let (root, mut wb, calls, mut host) = rig("edit-restart", catalog);
        std::fs::write(root.join("pulses").join("a.json"), b"{}").unwrap();
        wb.add_resource_resolver("zlc.pulse/", std::sync::Arc::new(move |path: &std::path::Path| Ok(json!({"read": path}))));
        add_open_node(&mut wb, &mut host, json!({"type_id": "player", "values": {"pulse": "a.json"}}));
        for kind in ["resolve_defaults", "editor_facts"] { answer_asked(&mut wb, &mut host, &calls, "player", kind, |_| Ok(json!({}))); }
        apply(&mut wb, &mut host, "start_node", json!({"node": "player"})).unwrap();
        event(&mut wb, Event::RunStarted { run: "player#1".into() }, &mut host);
        let row = |wb: &Workbench| wb.node_row(wb.node("player").unwrap(), &[], &FakeHost::default());
        wb.apply("edit_node", &json!({"node": "player", "values": {"plan": "x"}}), &Origin::Operator, 5, &mut host);
        let edited = wb.take_replies().pop().unwrap().1.unwrap();
        assert!(wb.node("player").unwrap().reading.is_some(), "the edit reads the file again");
        assert_eq!(row(&wb)["can_start"], true, "Restart stays offered: {}", row(&wb)["issues"]);
        wb.apply("start_node", &json!({"node": "player", "expected_draft_revision": edited["draft_revision"]}), &Origin::Operator, 6, &mut host);
        assert_eq!(wb.take_replies().pop().unwrap().1.unwrap()["phase"], "checking");
        settle(&mut wb, &mut host);
        for kind in ["resolve_defaults", "editor_facts"] { answer_asked(&mut wb, &mut host, &calls, "player", kind, |_| Ok(json!({}))); }
        assert_eq!(count(&calls, "stop player#1"), 1, "the run makes way for the Restart");
        event(&mut wb, Event::RunFinished { run: "player#1".into(), outcome: "stopped".into(), error: None, generation: None }, &mut host);
        let run = calls.borrow().1.last().cloned().unwrap();
        assert_eq!((run.run.as_str(), &run.values["plan"]), ("player#2", &json!("x")));
    }

    /// A node with an editor whose type answers its default draft in the catalogue (`sketch`).
    fn sketch_catalog() -> Value {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "sketch", "kind": "node", "label": "Sketch",
            "parameters": [{"name": "plan", "type": "text", "label": "Plan", "default": ""}],
            "node": {"node_kind": "measurement", "outputs": [], "queries": ["editor_facts"], "answers": {"editor_facts": {"marker": "catalogue"}}}}));
        catalog
    }

    /// A node just added (a board loading builds its nodes the same way) is drawn from its type's
    /// model while its plugin opens: that is no answer for its draft, so the row says the model is
    /// being updated until its own answer lands.
    #[test]
    fn a_node_whose_plugin_is_opening_says_its_editor_model_is_not_its_drafts() {
        let (_root, mut wb, calls, mut host) = rig("opening-pending", sketch_catalog());
        apply(&mut wb, &mut host, "add_node", json!({"type_id": "sketch"})).unwrap();
        let row = |wb: &Workbench| wb.node_row(wb.node("sketch").unwrap(), &[], &FakeHost::default());
        assert_eq!((&row(&wb)["form"]["editor_facts"]["marker"], &row(&wb)["form"]["editor_facts_pending"]), (&json!("catalogue"), &json!(true)));
        event(&mut wb, Event::Opened { instance: node_instance("sketch"), working_point: Value::Null }, &mut host);
        assert_eq!(row(&wb)["form"]["editor_facts_pending"], true);
        answer_asked(&mut wb, &mut host, &calls, "sketch", "editor_facts", |_| Ok(json!({"marker": "own"})));
        assert_eq!((&row(&wb)["form"]["editor_facts"]["marker"], &row(&wb)["form"]["editor_facts_pending"]), (&json!("own"), &json!(false)));
    }

    /// A node whose plugin failed keeps the model of its last answer: still its draft's until the
    /// draft is edited, then no longer, though nothing can be asked.
    #[test]
    fn a_failed_node_edited_since_its_last_answer_says_its_editor_model_is_not_its_drafts() {
        let (_root, mut wb, calls, mut host) = rig("failed-pending", sketch_catalog());
        add_open_node(&mut wb, &mut host, json!({"type_id": "sketch"}));
        answer_asked(&mut wb, &mut host, &calls, "sketch", "editor_facts", |_| Ok(json!({"marker": "own"})));
        let row = |wb: &Workbench| wb.node_row(wb.node("sketch").unwrap(), &[], &FakeHost::default());
        event(&mut wb, Event::Failed { instance: node_instance("sketch"), error: "the plugin process exited".into() }, &mut host);
        assert_eq!(row(&wb)["form"]["editor_facts_pending"], false, "still the answer for its draft");
        apply(&mut wb, &mut host, "edit_node", json!({"node": "sketch", "values": {"plan": "x"}})).unwrap();
        assert_eq!((&row(&wb)["form"]["editor_facts"]["marker"], &row(&wb)["form"]["editor_facts_pending"]), (&json!("own"), &json!(true)));
    }

    /// A discard is a call: every failure of it comes back as an answer, a refusal or a loss too,
    /// and nothing waits for its reply. Its reply asks nothing again; a query's answer does.
    #[test]
    fn a_discards_reply_asks_nothing_again() {
        let (_root, mut wb, calls, mut host) = lanes_rig("discard-reply", json!(LANES));
        for kind in LANES { answer_asked(&mut wb, &mut host, &calls, "lanes", kind, |_| Ok(json!({}))); }
        event(&mut wb, Event::Facts { instance: "mot_camera".into(), facts: json!({"temperature": 21}) }, &mut host);
        let refused = asked(&calls, "editor_facts");
        event(&mut wb, Event::Unanswered { ticket: refused, error: "refused: the plugin has too many pending calls".into() }, &mut host);
        let discard = wb.ticket(crate::Ticket::Discard);
        event(&mut wb, Event::Answered { ticket: discard, result: Err("refused: node/lanes already has 64 queued calls".into()) }, &mut host);
        assert_eq!(asked(&calls, "editor_facts"), refused);
    }

    /// The rig with a node `switcher` open on it: a switch its board may not do, and `queries`.
    fn switcher_rig(name: &str, queries: Value) -> (std::path::PathBuf, Workbench, Rc<RefCell<Calls>>, FakeHost) {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "switcher", "kind": "node", "label": "Switcher",
            "parameters": [{"name": "switch", "type": "bool", "label": "Switch", "default": true}],
            "node": {"node_kind": "measurement", "outputs": [], "queries": queries,
                     "devices": [{"capability": "sequencer.streamer", "argument": "sequencer", "protected_fields": []}]}}));
        let (root, mut wb, calls, mut host) = rig(name, catalog);
        add_open_node(&mut wb, &mut host, json!({"type_id": "switcher"}));
        (root, wb, calls, host)
    }

    /// The board says whether it can do the switch: not with the lanes of point 1.
    fn switch_availability(facts: &Value) -> Result<Value, String> {
        Ok(if facts["devices"]["sequencer"]["facts"] == trigger_lanes(1) { json!({"switch": "this board cannot"}) } else { json!({}) })
    }

    /// `admit` is asked in the same burst as availability, told the values as they then take effect.
    /// The board changes and availability's answer turns the switch off: admit is asked again, told
    /// the switch off, and a Start goes on it.
    #[test]
    fn an_availability_answer_that_switches_a_value_off_asks_admit_again() {
        let (_root, mut wb, calls, mut host) = switcher_rig("availability", json!(["resolve_field_availability", "admit"]));
        answer_asked(&mut wb, &mut host, &calls, "switcher", "resolve_field_availability", switch_availability);
        answer_asked(&mut wb, &mut host, &calls, "switcher", "admit", |_| Ok(json!([])));
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        answer_asked(&mut wb, &mut host, &calls, "switcher", "resolve_field_availability", switch_availability);
        let admit = flight_of(&wb, "switcher", "admit").expect("admit asked again");
        assert_eq!(told_to(&calls, admit)["values"]["switch"], false);
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "switcher"})).unwrap()["phase"], "checking");
        answer_asked(&mut wb, &mut host, &calls, "switcher", "admit", |_| Ok(json!([])));
        assert_eq!(calls.borrow().1.last().map(|run| (run.run.clone(), run.values["switch"].clone())), Some(("switcher#1".to_owned(), json!(false))));
    }

    /// camera_measurement's shape: availability, defaults and admit. Availability's question is
    /// refused once, so it lands after defaults (admit re-stamped meanwhile); its answer turns the
    /// switch off: admit is asked again then, and a Start goes on it.
    #[test]
    fn an_availability_answer_landing_after_defaults_asks_admit_again() {
        let (_root, mut wb, calls, mut host) = switcher_rig("availability-defaults", json!(["resolve_field_availability", "resolve_defaults", "admit"]));
        answer_asked(&mut wb, &mut host, &calls, "switcher", "resolve_field_availability", switch_availability);
        answer_asked(&mut wb, &mut host, &calls, "switcher", "resolve_defaults", |_| Ok(json!({})));
        answer_asked(&mut wb, &mut host, &calls, "switcher", "admit", |_| Ok(json!([])));
        event(&mut wb, Event::Facts { instance: "sequencer".into(), facts: trigger_lanes(1) }, &mut host);
        let refused = flight_of(&wb, "switcher", "resolve_field_availability").unwrap();
        event(&mut wb, Event::Unanswered { ticket: refused, error: "refused: node/switcher already has 64 queued calls".into() }, &mut host);
        answer_asked(&mut wb, &mut host, &calls, "switcher", "resolve_defaults", |_| Ok(json!({})));
        answer_asked(&mut wb, &mut host, &calls, "switcher", "resolve_field_availability", switch_availability);
        assert!(flight_of(&wb, "switcher", "admit").is_some(), "admit asked again");
        assert_eq!(apply(&mut wb, &mut host, "start_node", json!({"node": "switcher"})).unwrap()["phase"], "checking");
        answer_asked(&mut wb, &mut host, &calls, "switcher", "admit", |_| Ok(json!([])));
        assert_eq!(calls.borrow().1.last().map(|run| (run.run.clone(), run.values["switch"].clone())), Some(("switcher#1".to_owned(), json!(false))));
    }

    #[test]
    fn completed_run_still_opens_first_preview() {
        let (_root,mut wb,_calls,mut host)=rig("audit-short-preview",catalog());
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"camera_measurement"})).unwrap();
        host.signals.push(SignalInfo{name:"@logic/camera_measurement/frames".into(),owner:"camera_measurement".into(),generation:"g1".into(),published:true,sealed:true,shape:"(1,1,1)".into()});
        event(&mut wb,Event::RunFinished{run:"camera_measurement#1".into(),outcome:"completed".into(),error:None,generation:Some("g1".into())},&mut host);
        wb.open_previews(&mut host);
        assert_eq!(host.panels.len(),1);
    }

    #[test]
    fn auto_preview_reuses_the_declared_view_of_a_signal() {
        let signal = "@logic/camera_measurement/frames";
        let required = json!({"fate:cell_data:time": "x", "fate:cell_data:channel": ["scope-value", 2]});
        let mut types = catalog();
        types["types"][2]["node"]["previews"] = json!([{"output": "frames", "plot_kind": "curve", "semantic": required}]);
        let (_root, mut wb, _calls, mut host) = rig("preview-view", types);
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        host.add_panel("history", signal, "rolling", 100, json!({})).unwrap();
        let other = json!({"semantic": {"fate:cell_data:time": "x", "fate:cell_data:channel": ["scope-value", 0]}});
        host.add_panel("other-channel", signal, "curve", 1, other.clone()).unwrap();

        let start = json!({"node": "camera_measurement"});
        apply(&mut wb, &mut host, "start_node", start.clone()).unwrap();
        host.signals.push(SignalInfo { name: signal.into(), owner: "camera_measurement".into(), generation: "g1".into(),
                                       published: true, sealed: false, shape: "".into() });
        wb.open_previews(&mut host);
        assert_eq!(host.panels.len(), 3);
        assert_eq!(host.panels[0].kind, "rolling");
        assert_eq!(host.panels[1].target, other);
        assert_eq!(host.panels[2].kind, "curve");
        assert_eq!(host.panels[2].target["semantic"], required);

        // A later run asks for the same preview after the user has changed an unrelated setting.
        host.panels[2].target["semantic"]["reduction"] = json!("max");
        event(&mut wb, Event::RunFinished { run: "camera_measurement#1".into(), outcome: "completed".into(), error: None,
                                            generation: Some("g1".into()) }, &mut host);
        apply(&mut wb, &mut host, "start_node", start).unwrap();
        host.signals[0].generation = "g2".into();
        wb.open_previews(&mut host);
        assert_eq!(host.panels.len(), 3);
        assert_eq!(host.panels[2].target["semantic"]["reduction"], "max");

        // The operator turns the preview to another channel, then to a Rolling trend: it is
        // still the panel this preview opened, and the next run opens no other.
        host.panels[2].target["semantic"]["fate:cell_data:channel"] = json!(["scope-value", 1]);
        host.panels[2].kind = "rolling".into();
        event(&mut wb, Event::RunFinished { run: "camera_measurement#2".into(), outcome: "completed".into(), error: None,
                                            generation: Some("g2".into()) }, &mut host);
        apply(&mut wb, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        host.signals[0].generation = "g3".into();
        wb.open_previews(&mut host);
        assert_eq!(host.panels.len(), 3, "no second panel for the preview the operator changed");
    }
    #[test]
    fn a_failed_preparation_preserves_the_active_run() {
        let (_root,mut wb,calls,mut host)=rig("prepare-failure",catalog());
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"camera_measurement"})).unwrap();
        event(&mut wb,Event::RunStarted{run:"camera_measurement#1".into()},&mut host);
        wb.apply("start_node",&json!({"node":"camera_measurement"}),&Origin::Operator,2,&mut host);
        let ticket=wb.node("camera_measurement").unwrap().preparing.unwrap();
        assert_eq!(wb.run("camera_measurement#1").unwrap().state,"running");
        wb.on_event(Event::Answered{ticket,result:Err("build failed".into())},&mut host);
        assert_eq!(wb.run("camera_measurement#1").unwrap().state,"running");
        assert_eq!(count(&calls,"stop camera_measurement#1"),0);
        assert_eq!(wb.node_row(wb.node("camera_measurement").unwrap(),&[],&FakeHost::default())["state"],"warning");
    }
    /// Who holds a board while another client of its own pulse server does (its `held_by` fact) is the
    /// Device Manager's line and its row's, and its return is said too.
    #[test]
    fn a_board_held_by_another_client_is_said_on_the_device_line_and_row() {
        let (_root,mut wb,_calls,mut host)=rig("held-by",catalog());
        let facts=|held_by:Value|json!({"trigger_lanes":[],"held_by":held_by});
        event(&mut wb,Event::Facts{instance:"sequencer".into(),facts:facts(Value::Null)},&mut host);
        let role=wb.device_role("sequencer").to_owned();
        let row=|wb:&Workbench|wb.device_rows().into_iter().find(|row|row["instance_id"]=="sequencer").unwrap()["held_by"].clone();
        assert_eq!(row(&wb),Value::Null);
        event(&mut wb,Event::Facts{instance:"sequencer".into(),facts:facts(json!("192.168.50.1 (bench peer)"))},&mut host);
        assert_eq!(wb.report,(format!("{role}: held by 192.168.50.1 (bench peer)"),"warning"));
        assert_eq!(row(&wb),json!("192.168.50.1 (bench peer)"));
        event(&mut wb,Event::Facts{instance:"sequencer".into(),facts:facts(Value::Null)},&mut host);
        assert_eq!(wb.report,(format!("{role}: held here again"),"task"));
    }
    /// The console's line of a run follows it (lab 2026-11-12: after Stop and its run's end it still
    /// said "camera_measurement started"): started, is stopping, then how it ended -- while it is
    /// still the line shown; a later line of anything else stands.
    #[test]
    fn the_consoles_run_line_follows_the_run_to_its_end() {
        let (_root,mut wb,_calls,mut host)=rig("run-line",catalog());
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        let start=|wb:&mut Workbench,host:&mut FakeHost| {
            apply(wb,host,"start_node",json!({"node":"camera_measurement"})).unwrap();
            let run=wb.node("camera_measurement").unwrap().run.clone().unwrap();
            event(wb,Event::RunStarted{run:run.clone()},host);
            run
        };
        let run=start(&mut wb,&mut host);
        assert_eq!(wb.console_report,("camera_measurement started".into(),"task"));
        apply(&mut wb,&mut host,"stop_node",json!({"node":"camera_measurement"})).unwrap();
        assert_eq!(wb.console_report,("camera_measurement is stopping".into(),"task"));
        event(&mut wb,Event::RunFinished{run,outcome:"stopped".into(),error:None,generation:None},&mut host);
        assert_eq!(wb.console_report,("camera_measurement stopped".into(),"task"));
        let run=start(&mut wb,&mut host);
        event(&mut wb,Event::RunFinished{run,outcome:"failed".into(),error:Some(json!({"message":"the camera was lost"})),generation:None},&mut host);
        assert_eq!(wb.console_report,("camera_measurement failed: the camera was lost".into(),"error"));
        let run=start(&mut wb,&mut host);
        wb.console_note("layout saved to board.json".into());
        event(&mut wb,Event::RunFinished{run,outcome:"completed".into(),error:None,generation:None},&mut host);
        assert_eq!(wb.console_report,("layout saved to board.json".into(),"task"),"another line said since stands");
        let run=start(&mut wb,&mut host);
        event(&mut wb,Event::RunFinished{run,outcome:"completed".into(),error:None,generation:None},&mut host);
        assert_eq!(wb.console_report,("camera_measurement completed".into(),"task"));
    }
    #[test]
    fn a_panels_preparing_line_goes_once_it_has_drawn() {
        let (_root,mut wb,_calls,_host)=rig("panel-line",catalog());
        wb.console_panel_note("panel-6","panel-6 is preparing survival".into(),"task");
        wb.panels_drawn(["panel-2"]);
        assert_eq!(wb.console_report.0,"panel-6 is preparing survival","another panel's drawing leaves it");
        wb.panels_drawn(["panel-6"]);
        assert_eq!(wb.console_report,(String::new(),"idle"));
        // A later line is not taken away by the panel's drawing.
        wb.console_panel_note("panel-6","frames has not published yet; panel-6 remains ready".into(),"warning");
        wb.console_note("camera started".into());
        wb.panels_drawn(["panel-6"]);
        assert_eq!(wb.console_report.0,"camera started");
        // A panel closed before it drew takes its line with it.
        wb.console_panel_note("panel-7","panel-7 is preparing frames".into(),"task");
        wb.panel_closed("panel-7");
        assert_eq!(wb.console_report,(String::new(),"idle"));
    }

    #[test]
    fn a_restarted_run_says_it_was_restarted_and_a_displaced_one_why() {
        let (_root,mut wb,_calls,mut host)=rig("restart-reason",catalog());
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement", "node_id":"next_camera"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"camera_measurement"})).unwrap();
        event(&mut wb,Event::RunStarted{run:"camera_measurement#1".into()},&mut host);
        apply(&mut wb,&mut host,"start_node",json!({"node":"camera_measurement"})).unwrap();
        let run=wb.run("camera_measurement#1").unwrap();
        assert_eq!((run.state.as_str(),run.stop_reason.as_deref()),("stopping",Some("it was restarted")));
        event(&mut wb,Event::RunFinished{run:"camera_measurement#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        let restarted=wb.node("camera_measurement").unwrap().run.clone().unwrap();
        event(&mut wb,Event::RunStarted{run:restarted.clone()},&mut host);
        // Another node's start that needs the same camera: that run says so.
        apply(&mut wb,&mut host,"start_node",json!({"node":"next_camera"})).unwrap();
        assert_eq!(wb.run(&restarted).unwrap().stop_reason.as_deref(),Some("another start needs its devices"));
    }

    /// A run that fails because an upstream node's restart ended its source run says which
    /// node and why, down the chain (lab 2026-11-12: occupancy restarted mid-scan; frame
    /// survival failed "the source run was replaced", the scan "the source signal ended").
    #[test]
    fn a_consumer_failed_by_an_upstream_restart_names_the_restarted_node() {
        let mut catalog=catalog(); catalog["types"][3]["node"]["artifact_inputs"]=json!([]);
        for (type_id,input,output) in [("survival","occupied","survival"),("reader","survival","read")] {
            catalog["types"].as_array_mut().unwrap().push(json!({"type_id":type_id,"kind":"node","label":type_id,"parameters":[],
                "node":{"node_kind":"processor","inputs":[{"name":input,"delivery":"exact"}],"outputs":[{"name":output}]}}));
        }
        let (_root,mut wb,_calls,mut host)=rig("upstream-restart",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"occupancy","source_signal":"@logic/camera_measurement/frames"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"survival","source_signal":"@logic/occupancy/occupied"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"reader","source_signal":"@logic/survival/survival"}));
        for (signal,owner) in [("@logic/camera_measurement/frames","camera_measurement"),("@logic/occupancy/occupied","occupancy"),("@logic/survival/survival","survival")] {
            host.signals.push(SignalInfo{name:signal.into(),owner:owner.into(),generation:format!("{owner}-1"),published:true,sealed:false,shape:"".into()});
        }
        // One reads a panel's region of occupancy's sites.
        let panel=host.add_panel("","@logic/occupancy/occupied","image",1,Value::Null).unwrap();
        let region=format!("@logic/{panel}/roi_mean");
        host.signals.push(SignalInfo{name:region.clone(),owner:format!("{panel}/roi"),generation:"region-1".into(),published:true,sealed:false,shape:"".into()});
        add_open_node(&mut wb,&mut host,json!({"type_id":"reader","node_id":"beside","source_signal":region}));
        for node in ["occupancy","survival","reader","beside"] {
            if let Err(error)=apply(&mut wb,&mut host,"start_node",json!({"node":node})) { panic!("{node}: {error}"); }
            round(&mut wb,node,&mut host);
        }
        // The operator restarts occupancy: survival's source run is replaced, and so, through it, the reader's.
        apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"occupancy#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        event(&mut wb,Event::RunFinished{run:"survival#1".into(),outcome:"failed".into(),error:Some(json!({"message":"the source run was replaced"})),generation:None},&mut host);
        event(&mut wb,Event::RunFinished{run:"reader#1".into(),outcome:"failed".into(),
            error:Some(json!({"message":"nothing more comes of @logic/survival/survival, after 3 of the scan's 12 shots"})),generation:None},&mut host);
        event(&mut wb,Event::RunFinished{run:"beside#1".into(),outcome:"failed".into(),error:Some(json!({"message":"the source run was replaced"})),generation:None},&mut host);
        let error=|wb:&Workbench,node:&str|wb.node(node).unwrap().error.clone().unwrap();
        // The run's row says why it failed in the node's words.
        for (run,node) in [("survival#1","survival"),("reader#1","reader"),("beside#1","beside")] {
            let (told,said)=(wb.get_run(run).unwrap(),error(&wb,node)); assert!(said.ends_with(told["error"].as_str().unwrap()),"{run}: {told}; {said}");
        }
        assert!(error(&wb,"survival").ends_with("the source run was replaced (occupancy was stopped because it was restarted)"),"{}",error(&wb,"survival"));
        assert!(error(&wb,"reader").ends_with("after 3 of the scan's 12 shots (occupancy was stopped because it was restarted)"),"{}",error(&wb,"reader"));
        // A failure no upstream end explains says only what it says.
        apply(&mut wb,&mut host,"start_node",json!({"node":"reader"})).unwrap();
        let again=round(&mut wb,"reader",&mut host);
        event(&mut wb,Event::RunFinished{run:again.clone(),outcome:"failed".into(),error:Some(json!({"message":"bad input"})),generation:None},&mut host);
        assert!(error(&wb,"reader").ends_with("bad input"),"{}",error(&wb,"reader"));
        // One that fails by itself says why to those it takes with it, and to who asks for what it publishes.
        let fails=|wb:&mut Workbench,run:String,message:&str,host:&mut _|event(wb,Event::RunFinished{run,outcome:"failed".into(),error:Some(json!({"message":message})),generation:None},host);
        let (occupancy,survival)=(round(&mut wb,"occupancy",&mut host),round(&mut wb,"survival",&mut host));
        fails(&mut wb,occupancy,"no such mask",&mut host);
        fails(&mut wb,survival,"its source is gone",&mut host);
        assert!(error(&wb,"survival").ends_with("its source is gone (occupancy failed: no such mask)"),"{}",error(&wb,"survival"));
        assert!(wb.failed("@logic/occupancy/occupied").unwrap().ends_with("no such mask") && wb.failed("@logic/camera_measurement/frames").is_none());
    }

    /// A following processor's runs are the plugin host's, begun by the order that stands: a restart stops the
    /// run it is in and follows its new source at once, published or not; Stop ends it; what an order that
    /// stands no more had begun meanwhile is no run of the board.
    #[test]
    fn a_followers_runs_are_those_of_the_order_that_stands() {
        let mut catalog=catalog(); catalog["types"][3]["node"]["artifact_inputs"]=json!([]);
        let (_root,mut wb,calls,mut host)=rig("follow-orders",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement", "node_id":"next_camera"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"occupancy","source_signal":"@logic/camera_measurement/frames"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
        assert_eq!((wb.runs.len(),wb.node_row(wb.node("occupancy").unwrap(),&[],&FakeHost::default())["phase"].clone()),(0,json!("following")));
        assert_eq!(round(&mut wb,"occupancy",&mut host),"occupancy#1");
        assert_eq!((wb.run("occupancy#1").unwrap().state.as_str(),count(&calls,"adopt host-occupancy occupancy#1")),("running",1));
        let first=wb.node("occupancy").unwrap().follow.as_ref().unwrap().order;
        apply(&mut wb,&mut host,"edit_node",json!({"node":"occupancy","source_signal":"@logic/next_camera/frames"})).unwrap();
        apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
        assert_eq!(wb.run("occupancy#1").unwrap().state,"stopping");
        assert_eq!(calls.borrow().1.last().unwrap().source_signal,"@logic/next_camera/frames");
        // The order it had began one more before it was taken back.
        let late=|order|Event::Followed{instance:node_instance("occupancy"),order,hosted:"late".into(),of:some_run()};
        event(&mut wb,Event::RunFinished{run:"occupancy#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        event(&mut wb,late(first),&mut host);
        assert_eq!(wb.runs.len(),1);
        assert_eq!(round(&mut wb,"occupancy",&mut host),"occupancy#2");
        assert_eq!(wb.run("occupancy#2").unwrap().frozen.draft.source_signal,"@logic/next_camera/frames");
        let second=wb.node("occupancy").unwrap().follow.as_ref().unwrap().order;
        apply(&mut wb,&mut host,"stop_node",json!({"node":"occupancy"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"occupancy#2".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        event(&mut wb,late(second),&mut host);
        assert_eq!((wb.runs.len(),count(&calls,"adopt late occupancy#3")),(2,0));
        assert_eq!(wb.node_row(wb.node("occupancy").unwrap(),&[],&FakeHost::default())["phase"],"idle");
    }

    /// What a following processor runs by is its order's, whatever run it is in: the one before still stops when a new
    /// Start is refused, or when its process is lost, and neither is what its row says it runs by, what Revert goes back
    /// to, or what the next run the plugin host begins by that order is of.
    #[test]
    fn a_follower_runs_by_its_order_while_the_run_before_still_stops() {
        for lost in [false,true] {
            let mut catalog=catalog(); catalog["types"][3]["node"]["artifact_inputs"]=json!([]);
            let (_root,mut wb,_calls,mut host)=rig(if lost {"follow-order-lost"} else {"follow-order-refused"},catalog);
            add_open_node(&mut wb,&mut host,json!({"type_id":"occupancy","source_signal":"@logic/camera_measurement/frames"}));
            apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
            assert_eq!(round(&mut wb,"occupancy",&mut host),"occupancy#1");
            apply(&mut wb,&mut host,"edit_node",json!({"node":"occupancy","source_signal":"@logic/next_camera/frames"})).unwrap();
            apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
            assert_eq!(wb.run("occupancy#1").unwrap().state,"stopping");
            if lost {
                event(&mut wb,Event::Failed{instance:node_instance("occupancy"),error:"the plugin process exited".into()},&mut host);
                event(&mut wb,Event::Opened{instance:node_instance("occupancy"),working_point:Value::Null},&mut host);
            } else {
                wb.apply("start_node",&json!({"node":"occupancy"}),&Origin::Operator,20,&mut host);
                let ticket=wb.node("occupancy").unwrap().preparing.unwrap();
                event(&mut wb,Event::Answered{ticket,result:Err("not now".into())},&mut host);
            }
            assert_eq!(wb.node_row(wb.node("occupancy").unwrap(),&[],&FakeHost::default())["edited"],false,"lost: {lost}");
            apply(&mut wb,&mut host,"revert_node",json!({"node":"occupancy"})).unwrap();
            assert_eq!(wb.node("occupancy").unwrap().draft.source_signal,"@logic/next_camera/frames","lost: {lost}");
            event(&mut wb,Event::RunFinished{run:"occupancy#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
            assert_eq!(round(&mut wb,"occupancy",&mut host),"occupancy#2");
            assert_eq!(wb.run("occupancy#2").unwrap().frozen.draft.source_signal,"@logic/next_camera/frames","lost: {lost}");
        }
    }

    /// A Task that has the board takes nothing of a processor started before it: one that is not of its chain goes
    /// on with every run of its source, though no Start of it would be accepted now.
    #[test]
    fn a_processor_outside_a_tasks_chain_goes_on_while_the_task_runs() {
        let mut catalog=catalog(); catalog["types"][3]["node"]["artifact_inputs"]=json!([]);
        let (_root,mut wb,calls,mut host)=rig("follow-task",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"occupancy","source_signal":"@logic/other_camera/frames"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan","values":{"acquisition_logic":"camera_measurement"},"source_signal":"@logic/camera_measurement/frames"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
        round(&mut wb,"occupancy",&mut host);
        event(&mut wb,Event::RunFinished{run:"occupancy#1".into(),outcome:"completed".into(),error:None,generation:Some("g1".into())},&mut host);
        apply(&mut wb,&mut host,"start_node",json!({"node":"seamless_scan"})).unwrap();
        event(&mut wb,Event::RunStarted{run:"seamless_scan#1".into()},&mut host);
        assert_eq!(round(&mut wb,"occupancy",&mut host),"occupancy#2");
        assert_eq!(["occupancy#2","seamless_scan#1"].map(|run|wb.run(run).unwrap().state.clone()),["running","running"]);
        assert_eq!((count(&calls,"follow occupancy @logic/other_camera/frames"),count(&calls,"unfollow node/occupancy")),(1,0));
        assert!(apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).is_err());
        assert_eq!((wb.run("occupancy#2").unwrap().state.as_str(),count(&calls,"unfollow node/occupancy")),("running",0),"nor does that refusal end it");
    }

    /// A following processor whose process is lost goes on with its source once it is open again, unasked;
    /// one that does not open follows nothing, and says why.
    #[test]
    fn a_lost_follower_goes_on_once_it_is_open_again() {
        let mut catalog=catalog(); catalog["types"][3]["node"]["artifact_inputs"]=json!([]);
        let (_root,mut wb,calls,mut host)=rig("follow-lost",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"occupancy","source_signal":"@logic/camera_measurement/frames"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
        round(&mut wb,"occupancy",&mut host);
        let lost=|error:&str|Event::Failed{instance:node_instance("occupancy"),error:error.into()};
        // The host tells the end of the run it was in after it, as any run's.
        let over=|run:&str|Event::RunFinished{run:run.into(),outcome:"failed".into(),error:Some(json!({"type":"PluginLost","message":"the plugin process exited"})),generation:None};
        event(&mut wb,lost("the plugin process exited"),&mut host);
        event(&mut wb,over("occupancy#1"),&mut host);
        assert_eq!((wb.run("occupancy#1").unwrap().state.as_str(),count(&calls,"open node/occupancy occupancy")),("failed",2));
        event(&mut wb,Event::Opened{instance:node_instance("occupancy"),working_point:Value::Null},&mut host);
        assert_eq!(round(&mut wb,"occupancy",&mut host),"occupancy#2");
        assert_eq!((count(&calls,"follow occupancy @logic/camera_measurement/frames"),count(&calls,"unfollow node/occupancy")),(1,0),"its order stood");
        event(&mut wb,lost("the plugin process exited"),&mut host);
        event(&mut wb,over("occupancy#2"),&mut host);
        event(&mut wb,lost("No module named numpy"),&mut host);
        assert_eq!(count(&calls,"unfollow node/occupancy"),1);
        let node=wb.node("occupancy").unwrap();
        assert!(node.follow.is_none()&&node.error.as_deref()==Some("No module named numpy"),"{:?}",node.error);
    }

    /// The previews of a run the plugin host began open on what that run publishes, not on what the one before it left.
    #[test]
    fn a_followed_run_opens_its_previews_on_its_own_data() {
        let mut catalog=catalog(); catalog["types"][3]["node"]["artifact_inputs"]=json!([]);
        catalog["types"][3]["node"]["previews"]=json!([{"output":"occupied","plot_kind":"curve"}]);
        let (_root,mut wb,_calls,mut host)=rig("follow-preview",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"occupancy","source_signal":"@logic/camera_measurement/frames"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"occupancy"})).unwrap();
        round(&mut wb,"occupancy",&mut host);
        host.signals.push(SignalInfo{name:"@logic/occupancy/occupied".into(),owner:"occupancy".into(),generation:"g1".into(),published:true,sealed:false,shape:"".into()});
        assert!(wb.on_runtime(&mut host)&&host.panels.len()==1);
        event(&mut wb,Event::RunFinished{run:"occupancy#1".into(),outcome:"completed".into(),error:None,generation:Some("g1".into())},&mut host);
        host.panels.clear();
        round(&mut wb,"occupancy",&mut host);
        assert!(!wb.on_runtime(&mut host),"the run before it left this");
        host.signals[0].generation="g2".into();
        assert!(wb.on_runtime(&mut host)&&host.panels.len()==1);
    }

    /// Nodes started one after another take effect in that order: a processor still reading its files is in place
    /// before anything of its chain runs -- what feeds it, and what is fed through it, by a panel's region too -- however
    /// fast that comes.
    #[test]
    fn a_start_waits_for_the_processors_of_its_chain_that_are_still_starting() {
        let mut catalog=catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id":"survival","kind":"node","label":"survival","parameters":[],
            "node":{"node_kind":"processor","inputs":[{"name":"occupied","delivery":"exact"}],"outputs":[{"name":"survival"}]}}));
        let (root,mut wb,calls,mut host)=rig("follow-first",catalog);
        std::fs::write(root.join("calibration.json"),"{}").unwrap();
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"occupancy","source_signal":"@logic/camera_measurement/frames",
            "artifact_inputs":{"calibrations":[{"path":"calibration.json","frames":["rest"]}]}}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"survival","source_signal":"@logic/occupancy/occupied"}));
        let panel=host.add_panel("","@logic/survival/survival","curve",1,Value::Null).unwrap();
        add_open_node(&mut wb,&mut host,json!({"type_id":"seamless_scan","values":{"acquisition_logic":"camera_measurement"},"source_signal":format!("@logic/{panel}/roi_mean")}));
        settle(&mut wb,&mut host);
        // Asked for at once, by one who does not wait: occupancy's files are read meanwhile.
        let prepare=|wb:&mut Workbench,host:&mut FakeHost,node:&str| {
            let ticket=wb.node(node).unwrap().preparing.unwrap_or_else(||panic!("{node} is not being prepared"));
            wb.on_event(Event::Answered{ticket,result:Ok(json!({"prepared":format!("run-{node}")}))},host);
        };
        for (request,node) in ["occupancy","survival","seamless_scan"].into_iter().enumerate() {
            wb.apply("start_node",&json!({"node":node}),&Origin::Operator,10+request as u64,&mut host);
        }
        assert!(wb.take_replies().iter().all(|(_,reply)|reply.is_ok()));
        let reading=handed().0;
        prepare(&mut wb,&mut host,"survival");
        prepare(&mut wb,&mut host,"seamless_scan");
        assert!(at(&calls,"follow survival @logic/occupancy/occupied").is_some(),"what it follows need not be there");
        assert_eq!((at(&calls,"start seamless_scan#1"),&wb.node_row(wb.node("seamless_scan").unwrap(),&[],&host)["status"]),(None,&json!("waiting for occupancy")));
        for (ticket,_,work) in reading { wb.on_event(Event::Answered{ticket,result:work()},&mut host); }
        prepare(&mut wb,&mut host,"occupancy");
        let order=["follow occupancy @logic/camera_measurement/frames","start seamless_scan#1"].map(|call|at(&calls,call));
        assert!(order.iter().all(Option::is_some)&&order.is_sorted(),"{order:?} of {:?}",calls.borrow().0);
        // A processor given up is waited for no longer.
        apply(&mut wb,&mut host,"stop_node",json!({"node":"seamless_scan"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"seamless_scan#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        wb.apply("start_node",&json!({"node":"occupancy"}),&Origin::Operator,20,&mut host);
        wb.apply("start_node",&json!({"node":"camera_measurement"}),&Origin::Operator,21,&mut host);
        prepare(&mut wb,&mut host,"camera_measurement");
        assert_eq!(at(&calls,"start camera_measurement#1"),None);
        wb.apply("stop_node",&json!({"node":"occupancy"}),&Origin::Operator,22,&mut host);
        assert!(at(&calls,"start camera_measurement#1").is_some());
        settle(&mut wb,&mut host);
    }

    /// A recipe's nodes start in its order, each once the one before it has started: a follower that reads a file
    /// first is not passed by, and refused for, the Task the recipe ends with. One that does not start ends it, and says so.
    #[test]
    fn a_recipe_starts_each_node_once_the_one_before_it_has() {
        let (root,mut wb,calls,mut host)=rig("recipe-order",catalog());
        let node=|id:&str,source:&str,values:Value,devices:Value,artifacts:Value|json!({"node_id":id,"api_name":id,"values":values,"source_signal":source,
            "device_keys":devices,"artifact_inputs":artifacts,"auto_preview":false});
        let layout=json!({"format":"zlc.console-board","panels":[],"logic":[
            node("camera_measurement","",json!({}),json!({"camera":"mot_camera"}),json!({})),
            node("occupancy","@logic/camera_measurement/frames",json!({}),json!({}),json!({"calibrations":[{"path":"calibration.json","frames":["rest"]}]})),
            node("seamless_scan","@logic/occupancy/occupied",json!({"acquisition_logic":"camera_measurement"}),json!({"sequencer":"sequencer"}),json!({}))]});
        let recipe=json!({"format":"zlc.experiment-recipe","name":"short","title":"","description":"","layout":"short.layout.json","parameters":{},
            "followers":["occupancy"],"entry_node":"seamless_scan","result_panels":[],"requirements":[],"completion":"","save":""});
        std::fs::create_dir_all(root.join("recipes")).unwrap();
        std::fs::write(root.join("recipes/short.recipe.json"),recipe.to_string()).unwrap();
        std::fs::write(root.join("recipes/short.layout.json"),layout.to_string()).unwrap();
        std::fs::write(root.join("calibration.json"),"{}").unwrap();
        let run=|wb:&mut Workbench,host:&mut FakeHost| {
            apply(wb,host,"run_recipe",json!({"name":"short","parameters":{}})).unwrap();
            for node in ["camera_measurement","occupancy","seamless_scan"] { event(wb,Event::Opened{instance:node_instance(node),working_point:Value::Null},host); }
        };
        run(&mut wb,&mut host);
        let order=["follow occupancy @logic/camera_measurement/frames","start seamless_scan#1"].map(|call|at(&calls,call));
        assert!(order.iter().all(Option::is_some)&&order.is_sorted(),"{order:?} of {:?}; {:?}",calls.borrow().0,wb.notes);
        apply(&mut wb,&mut host,"stop_node",json!({"node":"seamless_scan"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"seamless_scan#1".into(),outcome:"stopped".into(),error:None,generation:None},&mut host);
        apply(&mut wb,&mut host,"stop_node",json!({"node":"occupancy"})).unwrap();
        // The file goes between the check and the Start.
        std::fs::remove_file(root.join("calibration.json")).unwrap();
        run(&mut wb,&mut host);
        assert_eq!(calls.borrow().1.iter().filter(|run|run.node_id=="seamless_scan").count(),1);
        assert!(wb.notes.iter().any(|note|note.starts_with("recipe: ")&&note.contains("calibration.json does not exist")),"{:?}",wb.notes);
        // The node it waits for is taken away.
        std::fs::write(root.join("calibration.json"),"{}").unwrap();
        apply(&mut wb,&mut host,"run_recipe",json!({"name":"short","parameters":{}})).unwrap();
        for node in ["camera_measurement","seamless_scan"] { event(&mut wb,Event::Opened{instance:node_instance(node),working_point:Value::Null},&mut host); }
        wb.on_event(Event::Opened{instance:node_instance("occupancy"),working_point:Value::Null},&mut host);
        for (ticket,_,read) in handed().0 { wb.on_event(Event::Answered{ticket,result:read()},&mut host); }
        assert!(wb.node("occupancy").unwrap().starting());
        wb.apply("remove_node",&json!({"node":"occupancy"}),&Origin::Operator,30,&mut host);
        let ended=|wb:&Workbench|wb.board.recipe.as_ref().is_some_and(|recipe|recipe.ended.is_some())&&wb.notes.iter().any(|note|note=="recipe: occupancy did not start: it was removed");
        assert!(ended(&wb),"{:?}",wb.notes);
        settle(&mut wb,&mut host);
        // Or before any is asked: one of the same name added later starts nothing.
        wb.notes.clear();
        apply(&mut wb,&mut host,"run_recipe",json!({"name":"short","parameters":{}})).unwrap();
        apply(&mut wb,&mut host,"remove_node",json!({"node":"occupancy"})).unwrap();
        assert!(ended(&wb),"{:?}",wb.notes);
        let begun=calls.borrow().1.len();
        apply(&mut wb,&mut host,"add_node",json!({"type_id":"occupancy","node_id":"occupancy","source_signal":"@logic/camera_measurement/frames",
            "artifact_inputs":{"calibrations":[{"path":"calibration.json","frames":["rest"]}]}})).unwrap();
        for node in ["camera_measurement","occupancy","seamless_scan"] { event(&mut wb,Event::Opened{instance:node_instance(node),working_point:Value::Null},&mut host); }
        assert_eq!(calls.borrow().1.len(),begun);
        // A client is told what its last node's Start came to, or why the recipe did not get there.
        for (request,file) in [(41,Some("{}")),(42,None)] {
            if file.is_none() { std::fs::remove_file(root.join("calibration.json")).unwrap(); }
            assert_eq!(client(&mut wb,&mut host,"run_recipe",json!({"name":"short","parameters":{}}),request),None);
            for node in ["camera_measurement","occupancy","seamless_scan"] {
                assert_eq!(told(&mut wb,request),None);
                event(&mut wb,Event::Opened{instance:node_instance(node),working_point:Value::Null},&mut host);
            }
            let reply=told(&mut wb,request).unwrap();
            if file.is_none() { assert!(reply.as_ref().unwrap_err().contains("calibration.json does not exist"),"{reply:?}"); continue; }
            let run=wb.node("seamless_scan").unwrap().run.clone().unwrap();
            assert_eq!(reply,Ok(json!({"recipe":"short","nodes":["occupancy","seamless_scan"],"notes":[],"result_panels":[],"node":"seamless_scan","run":run})));
            finished(&mut wb,&mut host,&run);
            apply(&mut wb,&mut host,"stop_node",json!({"node":"occupancy"})).unwrap();
        }
    }

    /// On saved data, where a processor's run is of what stands, one that reads another starts once that is done,
    /// whichever was asked for first; and one that reads what a panel makes of another's, once that is made again.
    #[test]
    fn on_saved_data_a_processor_waits_for_the_one_it_reads() {
        let mut catalog=catalog();
        for (name,output) in [("derive","derived"),("fit","fitted")] {
            catalog["types"].as_array_mut().unwrap().push(json!({"type_id":name,"kind":"node","label":name,"parameters":[],
                "node":{"node_kind":"processor","inputs":[{"name":"signal","delivery":"exact"}],"outputs":[{"name":output}]}}));
        }
        let calls=Rc::new(RefCell::new(Calls::default()));
        let mut wb=Workbench::document(&scratch("saved-order"),Box::new(FakePlugins{calls:calls.clone(),catalog})).unwrap();
        let mut host=FakeHost::default();
        add_open_node(&mut wb,&mut host,json!({"type_id":"derive","source_signal":"@figure/1/data"}));
        add_open_node(&mut wb,&mut host,json!({"type_id":"fit","source_signal":"@logic/derive/derived"}));
        for (request,node) in ["fit","derive"].into_iter().enumerate() {
            wb.apply("start_node",&json!({"node":node}),&Origin::Operator,10+request as u64,&mut host);
        }
        settle(&mut wb,&mut host);
        assert!(at(&calls,"start derive#1").is_some()&&at(&calls,"start fit#1").is_none(),"{:?}",calls.borrow().0);
        assert_eq!(wb.node_row(wb.node("fit").unwrap(),&[],&host)["status"],"waiting for derive");
        event(&mut wb,Event::RunFinished{run:"derive#1".into(),outcome:"completed".into(),error:None,generation:Some("g1".into())},&mut host);
        assert!(at(&calls,"start fit#1").is_some());
        event(&mut wb,Event::RunFinished{run:"fit#1".into(),outcome:"completed".into(),error:None,generation:Some("g2".into())},&mut host);
        // Neither can wait for the other: a node made from its own output does not start, and says so.
        apply(&mut wb,&mut host,"edit_node",json!({"node":"derive","source_signal":"@logic/fit/fitted"})).unwrap();
        let refused=apply(&mut wb,&mut host,"start_node",json!({"node":"derive"})).unwrap_err();
        assert_eq!(refused,"Draft: fit/fitted is made from derive's own output");
        // Through a panel's region.
        let of=|output:&str|PanelContent{panel:"panel-1".into(),signal:output.into(),kind:"curve".into(),window:1,target:Value::Null,outputs:Vec::new()};
        const REGION:&str="@logic/panel-1/roi_mean";
        host.panels=vec![of("@logic/fit/fitted")];
        apply(&mut wb,&mut host,"edit_node",json!({"node":"derive","source_signal":REGION})).unwrap();
        let refused=apply(&mut wb,&mut host,"start_node",json!({"node":"derive"})).unwrap_err();
        assert_eq!(refused,"Draft: panel-1/roi_mean is made from derive's own output");
        host.panels=vec![of("@logic/derive/derived")];
        apply(&mut wb,&mut host,"edit_node",json!({"node":"derive","source_signal":"@figure/1/data"})).unwrap();
        apply(&mut wb,&mut host,"edit_node",json!({"node":"fit","source_signal":REGION})).unwrap();
        for node in ["fit","derive"] { wb.apply("start_node",&json!({"node":node}),&Origin::Operator,20,&mut host); }
        settle(&mut wb,&mut host);
        let begun=|node:&str|calls.borrow().1.iter().filter(|run|run.node_id==node).count();
        let status=|wb:&Workbench,host:&FakeHost|wb.node_row(wb.node("fit").unwrap(),&[],host)["status"].clone();
        assert_eq!((begun("derive"),begun("fit"),status(&wb,&host)),(2,1,json!("waiting for derive")));
        host.unsettled.push(REGION.into());
        event(&mut wb,Event::RunFinished{run:"derive#2".into(),outcome:"completed".into(),error:None,generation:Some("g3".into())},&mut host);
        assert_eq!((begun("fit"),status(&wb,&host)),(1,json!("waiting for panel-1/roi_mean")));
        host.unsettled.clear();
        wb.on_runtime(&mut host);
        assert_eq!(begun("fit"),2);
        event(&mut wb,Event::RunFinished{run:"fit#2".into(),outcome:"completed".into(),error:None,generation:Some("g4".into())},&mut host);
        // Two that come to read each other while they start, a panel between them given another signal, wait for neither.
        host.panels=vec![of("@logic/derive/derived"),PanelContent{panel:"panel-2".into(),..of("@figure/1/data")}];
        apply(&mut wb,&mut host,"edit_node",json!({"node":"derive","source_signal":"@logic/panel-2/roi_mean"})).unwrap();
        for node in ["fit","derive"] { wb.apply("start_node",&json!({"node":node}),&Origin::Operator,30,&mut host); }
        host.panels[1].signal="@logic/fit/fitted".into();
        settle(&mut wb,&mut host);
        assert_eq!((begun("derive"),begun("fit")),(3,3),"{:?}",status(&wb,&host));
    }

    /// On saved data what completed last stands: a draft edited since is told from it, and goes back to it, also once a
    /// Start of that draft was taken back.
    #[test]
    fn on_saved_data_what_completed_stands_after_a_start_is_taken_back() {
        let mut catalog=catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id":"derive","kind":"node","label":"derive","parameters":[{"name":"order","type":"int","label":"Order","default":1}],
            "node":{"node_kind":"processor","inputs":[{"name":"signal","delivery":"exact"}],"outputs":[{"name":"derived"}]}}));
        let mut wb=Workbench::document(&scratch("saved-stands"),Box::new(FakePlugins{calls:Rc::default(),catalog})).unwrap();
        let mut host=FakeHost::default();
        add_open_node(&mut wb,&mut host,json!({"type_id":"derive","source_signal":"@figure/1/data","values":{"order":2}}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"derive"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"derive#1".into(),outcome:"completed".into(),error:None,generation:Some("g1".into())},&mut host);
        apply(&mut wb,&mut host,"edit_node",json!({"node":"derive","values":{"order":3}})).unwrap();
        let status=|wb:&Workbench|wb.node_row(wb.node("derive").unwrap(),&[],&FakeHost::default())["status"].clone();
        assert_eq!(status(&wb),"completed · edited");
        wb.apply("start_node",&json!({"node":"derive"}),&Origin::Operator,20,&mut host);
        assert!(wb.node("derive").unwrap().preparing.is_some());
        apply(&mut wb,&mut host,"stop_node",json!({"node":"derive"})).unwrap();
        assert_eq!(status(&wb),"completed · edited");
        apply(&mut wb,&mut host,"revert_node",json!({"node":"derive"})).unwrap();
        assert_eq!((wb.node("derive").unwrap().draft.values["order"].clone(),status(&wb)),(json!(2),json!("completed")));
    }

    /// A board waits for a start under way as it does for a run, and replaces the current one when that is given up.
    #[test]
    fn a_board_replaced_waits_for_no_start_that_was_given_up() {
        let (_root,mut wb,_calls,mut host)=rig("replace-start",catalog());
        for node in ["camera_measurement","camera_measurement"] { add_open_node(&mut wb,&mut host,json!({"type_id":node})); }
        let nodes:Vec<String>=wb.nodes.iter().map(|node|node.id.clone()).collect();
        apply(&mut wb,&mut host,"start_node",json!({"node":nodes[0]})).unwrap();
        assert_eq!(apply(&mut wb,&mut host,"clear_board",json!({"stop_running":true})).unwrap()["replaced"],false);
        wb.apply("start_node",&json!({"node":nodes[1]}),&Origin::Operator,10,&mut host);
        wb.on_event(Event::RunFinished{run:format!("{}#1",nodes[0]),outcome:"stopped".into(),error:None,generation:None},&mut host);
        assert_eq!(wb.nodes.len(),2,"the other is being started");
        wb.apply("stop_node",&json!({"node":nodes[1]}),&Origin::Operator,11,&mut host);
        assert!(wb.nodes.is_empty()&&wb.console_report.0=="board cleared","{:?}",wb.console_report);
        settle(&mut wb,&mut host);
    }

    #[test]
    fn stopped_or_superseded_preparations_are_discarded() {
        let (_root,mut wb,calls,mut host)=rig("prepare-cancel",catalog());
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        wb.apply("start_node",&json!({"node":"camera_measurement"}),&Origin::Operator,2,&mut host);
        let first=wb.node("camera_measurement").unwrap().preparing.unwrap();
        wb.apply("start_node",&json!({"node":"camera_measurement"}),&Origin::Operator,3,&mut host);
        let second=wb.node("camera_measurement").unwrap().preparing.unwrap();
        wb.on_event(Event::Answered{ticket:first,result:Ok(json!({"prepared":"old"}))},&mut host);
        wb.apply("stop_node",&json!({"node":"camera_measurement"}),&Origin::Operator,4,&mut host);
        wb.on_event(Event::Answered{ticket:second,result:Ok(json!({"prepared":"stopped"}))},&mut host);
        assert!(calls.borrow().1.is_empty());
        let disposed:Vec<Value>=calls.borrow().2.iter().filter(|(op,..)|op=="run.discard").map(|(_,_,params)|params["prepared"].clone()).collect();
        assert_eq!(disposed,vec![json!("old"),json!("stopped")]);
    }

    #[test]
    fn replacing_a_device_cancels_its_unstarted_candidate() {
        let (_root,mut wb,calls,mut host)=rig("device-prepare-cancel",catalog());
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        wb.apply("start_node",&json!({"node":"camera_measurement"}),&Origin::Operator,2,&mut host);
        let ticket=wb.node("camera_measurement").unwrap().preparing.unwrap();
        wb.close_device("mot_camera",&mut host).unwrap();
        wb.on_event(Event::Answered{ticket,result:Ok(json!({"prepared":"closed-device"}))},&mut host);
        assert!(calls.borrow().1.is_empty());
        assert!(calls.borrow().2.iter().any(|(op,_,params)|op=="run.discard" && params["prepared"]=="closed-device"));
    }

    #[test]
    fn only_the_latest_device_read_can_replace_its_fields() {
        let (_root,mut wb,calls,mut host)=rig("device-read-order",catalog());
        wb.read_device("mot_camera",None,false,Reread::Whole,None).unwrap(); let old=asked(&calls,"fields");
        wb.read_device("mot_camera",None,false,Reread::Whole,None).unwrap(); let fresh=asked(&calls,"fields");
        wb.on_event(Event::Answered{ticket:fresh,result:Ok(json!({"marker":"fresh"}))},&mut host);
        wb.on_event(Event::Answered{ticket:old,result:Ok(json!({"marker":"old"}))},&mut host);
        assert_eq!(wb.devices["mot_camera"].fields.as_ref().unwrap()["marker"],"fresh");
    }

    #[test]
    fn a_selection_changed_away_and_back_still_rejects_its_old_reply() {
        let mut catalog=catalog();
        catalog["types"][2]["node"]["selection_mappings"]=json!([{"plot_kind":"image","selector_kind":"area","draft_fields":["frames_per_cycle"]}]);
        let (_root,mut wb,calls,mut host)=rig("selection-order",catalog);
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        let select=|wb:&mut Workbench, coordinate|{wb.panel_selection("p","@logic/camera_measurement/frames",Some(&json!({"plot_kind":"image","selector_kind":"area","coordinate":coordinate})),&json!({}));};
        select(&mut wb,1);let old=asked(&calls,"selection_patch");
        select(&mut wb,2);select(&mut wb,1);
        assert_eq!(asked(&calls,"selection_patch"),old,"one region's question in flight at a time");
        wb.on_event(Event::Answered{ticket:old,result:Ok(json!({"frames_per_cycle":2}))},&mut host);
        assert_eq!(wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"],1);
        let fresh=asked(&calls,"selection_patch");assert_ne!(old,fresh);
        wb.on_event(Event::Answered{ticket:fresh,result:Ok(json!({"frames_per_cycle":3}))},&mut host);
        assert_eq!(wb.node("camera_measurement").unwrap().draft.values["frames_per_cycle"],3);
    }

    #[test]
    fn restarting_a_parent_cancels_its_child_before_the_parent_finishes() {
        let (mut wb,calls,mut host)=acquisition_pair(false);
        apply(&mut wb,&mut host,"start_node",json!({"node":"seamless_scan"})).unwrap();
        assert_eq!(wb.run("seamless_scan#1").unwrap().state,"stopping");
        assert_eq!(wb.run("camera_measurement#1").unwrap().state,"stopping");
        assert_eq!(count(&calls,"acquired seamless_scan#1 55 false"),1);
    }

    #[test]
    fn recreating_a_node_never_reuses_a_previous_run_identity() {
        let (_root,mut wb,calls,mut host)=rig("run-identity",catalog());
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"camera_measurement"})).unwrap();
        event(&mut wb,Event::RunFinished{run:"camera_measurement#1".into(),outcome:"completed".into(),error:None,generation:None},&mut host);
        apply(&mut wb,&mut host,"remove_node",json!({"node":"camera_measurement"})).unwrap();
        add_open_node(&mut wb,&mut host,json!({"type_id":"camera_measurement"}));
        apply(&mut wb,&mut host,"start_node",json!({"node":"camera_measurement"})).unwrap();
        assert_eq!(calls.borrow().1.last().unwrap().run,"camera_measurement#2");
        event(&mut wb,Event::RunStarted{run:"camera_measurement#2".into()},&mut host);
        event(&mut wb,Event::RunReady{run:"camera_measurement#1".into()},&mut host);
        assert_eq!(wb.run("camera_measurement#2").unwrap().state,"running");
        assert!(!wb.run("camera_measurement#2").unwrap().ready);
    }

    #[test]
    fn queued_lifecycle_replies_cannot_open_or_fail_a_replacement() {
        let (_root,mut wb,_calls,mut host)=rig("lifecycle-reply",catalog());
        apply(&mut wb,&mut host,"add_node",json!({"type_id":"camera_measurement"})).unwrap();
        let current=std::sync::Arc::new(std::sync::atomic::AtomicU64::new(2));
        let opened=||Event::Opened{instance:node_instance("camera_measurement"),working_point:Value::Null};
        wb.on_event(Event::Lifecycle{current:current.clone(),revision:1,event:Box::new(opened())},&mut host);
        assert_eq!(wb.node("camera_measurement").unwrap().instance,crate::logic::Instance::Opening);
        wb.on_event(Event::Lifecycle{current:current.clone(),revision:2,event:Box::new(opened())},&mut host);
        wb.on_event(Event::Lifecycle{current,revision:1,event:Box::new(Event::Failed{instance:node_instance("camera_measurement"),error:"old open failed".into()})},&mut host);
        assert_eq!(wb.node("camera_measurement").unwrap().instance,crate::logic::Instance::Open);
    }

    /// An instance lost before the answer to its open is heard has failed: that answer does not open it.
    #[test]
    fn what_was_lost_since_it_opened_is_not_open() {
        let (_root, mut wb, _calls, mut host) = rig("lost-as-opened", catalog());
        apply(&mut wb, &mut host, "add_node", json!({"type_id": "camera_measurement"})).unwrap();
        let node = node_instance("camera_measurement");
        for instance in [node.as_str(), "mot_camera"] {
            event(&mut wb, Event::Failed { instance: instance.into(), error: "the plugin process exited".into() }, &mut host);
            event(&mut wb, Event::Opened { instance: instance.into(), working_point: json!({}) }, &mut host);
        }
        assert_eq!(wb.node("camera_measurement").unwrap().instance, crate::logic::Instance::Failed("the plugin process exited".into()));
        assert_eq!(wb.devices["mot_camera"].error.as_deref(), Some("the plugin process exited"));
    }

    #[test]
    fn a_failed_device_close_is_visible_and_apply_retries_close_before_open() {
        let (_root,mut wb,calls,mut host)=rig("failed-close",catalog());
        wb.close_device("mot_camera",&mut host).unwrap();
        event(&mut wb,Event::Closed{instance:"mot_camera".into(),error:Some("handle still held".into())},&mut host);
        assert!(wb.devices["mot_camera"].close_failed);
        assert_eq!(wb.device_rows().iter().find(|row| row["instance_id"]=="mot_camera").unwrap()["close_failed"],true);
        assert!(wb.devices["mot_camera"].error.as_ref().unwrap().contains("handle still held"));
        let opened=count(&calls,"open mot_camera camera.virtual_mot");
        apply(&mut wb,&mut host,"apply_devices",json!({})).unwrap();
        assert_eq!(count(&calls,"open mot_camera camera.virtual_mot"),opened);
        assert_eq!(count(&calls,"close mot_camera"),2);
        event(&mut wb,Event::Closed{instance:"mot_camera".into(),error:None},&mut host);
        assert_eq!(count(&calls,"open mot_camera camera.virtual_mot"),opened+1);
        assert!(!wb.devices["mot_camera"].close_failed);
    }

    #[test]
    fn shutdown_never_reports_success_while_a_device_close_failed() {
        let (_root,mut wb,_calls,mut host)=rig("shutdown-refusal",catalog());
        apply(&mut wb,&mut host,"shut_down_devices",json!({})).unwrap();
        event(&mut wb,Event::Closed{instance:"mot_camera".into(),error:Some("handle still held".into())},&mut host);
        event(&mut wb,Event::Closed{instance:"sequencer".into(),error:None},&mut host);
        assert!(wb.apparatus_state()["report"]["text"].as_str().unwrap().contains("did not shut down"));
        assert!(wb.devices["mot_camera"].close_failed);
    }

    fn snapshot_calls(calls: &Rc<RefCell<Calls>>) -> Vec<(String, u64)> {
        calls.borrow().0.iter().filter_map(|call| {
            let words: Vec<&str> = call.split(' ').collect();
            (words.len() == 4 && words[0] == "call" && words[3] == "snapshot").then(|| (words[1].to_owned(), words[2].parse().unwrap()))
        }).collect()
    }

    fn snapshot_reply(calls: &Rc<RefCell<Calls>>, run: &str, ticket: u64) -> Option<Result<Value, String>> {
        calls.borrow().3.iter().rev().find(|(owner, id, _)| owner == run && *id == ticket).map(|(_, _, value)| value.clone())
    }

    /// Configuration owns the capture boundary; failed/missing readbacks remain explicit.
    #[test]
    fn acquisition_snapshot_reads_only_after_configuration_and_keeps_readback_errors() {
        let root = scratch("bench");
        let mut catalog = catalog();
        catalog["types"][3]["node"]["artifact_inputs"] = json!([]);
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "rf.virtual", "kind": "device", "family": "rf", "label": "Virtual RF",
            "capabilities": ["rf.source"], "parameters": []}));
        std::fs::write(root.join("apparatus.json"), r#"{"format": "zlc.installation",
            "simulation": {"image_shape_yx": [96, 128], "grid_shape_yx": [5, 7], "seed": 0, "world_profile": ""},
            "devices": [{"instance_id": "mot_camera", "role": "mot_camera", "type_id": "camera.virtual_mot", "parameters": {}},
                        {"instance_id": "rf", "role": "Trap RF", "type_id": "rf.virtual", "parameters": {}},
                        {"instance_id": "spare", "role": "spare", "type_id": "camera.virtual_mot", "parameters": {}},
                        {"instance_id": "old_remote", "role": "old remote", "type_id": "camera.virtual_mot", "parameters": {}},
                        {"instance_id": "sequencer", "role": "sequencer", "type_id": "sequencer.virtual", "parameters": {}},
                        {"instance_id": "basler", "role": "basler", "type_id": "camera.pylon", "parameters": {}}]}"#).unwrap();
        let calls = Rc::new(RefCell::new(Calls::default()));
        let mut workbench = Workbench::new(&root, Box::new(FakePlugins { calls: calls.clone(), catalog })).unwrap();
        let mut host = FakeHost::default();
        apply(&mut workbench, &mut host, "apply_devices", json!({})).unwrap();
        for (device, reports) in [("mot_camera", true), ("rf", true), ("spare", false), ("sequencer", true)] {
            event(&mut workbench, Event::Opened { instance: device.into(), working_point: json!({"state": "open", "snapshot": reports}) }, &mut host);
        }
        let endpoint = json!({"publisher":"camera-pc", "host":"192.0.2.1", "port":18859, "instance_id":"camera"});
        workbench.devices.get_mut("mot_camera").unwrap().working_point["remote"] = endpoint.clone();
        event(&mut workbench, Event::Disconnected { instance: "basler".into(), call: "values".into(), error: "gone".into() }, &mut host);
        let old_endpoint = json!({"publisher":"old-pc", "host":"192.0.2.2", "port":18859, "instance_id":"camera"});
        event(&mut workbench, Event::Opened { instance: "old_remote".into(), working_point: json!({"state":"open", "snapshot":null,
            "snapshot_unavailable":"the publisher does not advertise snapshots; update the publishing computer", "remote":old_endpoint}) }, &mut host);
        add_open_node(&mut workbench, &mut host, json!({"type_id": "camera_measurement"}));
        add_open_node(&mut workbench, &mut host, json!({"type_id": "occupancy", "source_signal": "@logic/camera_measurement/frames"}));
        add_open_node(&mut workbench, &mut host, json!({"type_id": "seamless_scan", "values": {"acquisition_logic": "camera_measurement"},
            "source_signal": "@logic/camera_measurement/frames"}));
        // The Pulse Editor plays its own pulse (On Pulse) while the camera measurement starts.
        workbench.device_users().lock().unwrap().insert("sequencer".into(), "PulseGUI".into());
        apply(&mut workbench, &mut host, "start_node", json!({"node": "camera_measurement"})).unwrap();
        assert!(snapshot_calls(&calls).is_empty(), "Start must not record the pre-configuration bench");
        let spec = calls.borrow().1.last().cloned().unwrap();
        assert_eq!(spec.run, "camera_measurement#1");
        assert!(spec.record_devices);
        event(&mut workbench, Event::RunStarted { run: spec.run.clone() }, &mut host);
        event(&mut workbench, Event::RunSnapshot { run: spec.run.clone(), ticket: 101, wait: false }, &mut host);
        let asked: Vec<String> = snapshot_calls(&calls).into_iter().map(|(device, _)| device).collect();
        assert_eq!(asked, ["mot_camera", "rf", "sequencer"], "each device that reports, at once");
        assert!(snapshot_reply(&calls, &spec.run, 101).is_none(), "capture waits for each readback");
        let answer = |workbench: &mut Workbench, host: &mut FakeHost, device: &str, result: Result<Value, String>| {
            let ticket = snapshot_calls(&calls).iter().rev().find(|(asked, _)| asked == device).unwrap().1;
            event(workbench, Event::Answered { ticket, result }, host);
        };
        answer(&mut workbench, &mut host, "mot_camera", Ok(json!({"values": {"exposure": 0.02}, "provenance": {"settings_epoch": 3},
            "transport":{"camera_bus":"USB"}, "role": "not the core's"})));
        answer(&mut workbench, &mut host, "rf", Err("timeout: snapshot did not answer within 2.0 s".into()));
        assert!(snapshot_reply(&calls, &spec.run, 101).is_none());
        let board = json!({"loaded": true, "firing": true, "digest": "5f0c", "snapshot": {"program": {"digest": "5f0c"}, "pulse": {"name": "imaging"}}});
        answer(&mut workbench, &mut host, "sequencer", Ok(board.clone()));
        let bench = snapshot_reply(&calls, &spec.run, 101).unwrap().unwrap();
        assert_eq!(bench["phase"], "acquisition");
        assert_eq!(bench["context"], spec.run);
        assert!(bench["taken_at"].as_str().unwrap().ends_with("+00:00"));
        assert!(bench["completed_at"].as_str().unwrap() >= bench["taken_at"].as_str().unwrap());
        assert_eq!(bench["devices"], json!({
            "basler": {"type_id": "camera.pylon", "role": "basler", "unavailable": format!("failed: {}", workbench.devices["basler"].error.clone().unwrap())},
            "mot_camera": {"type_id": "camera.virtual_mot", "role": "mot_camera", "values": {"exposure": 0.02}, "provenance": {"settings_epoch": 3},
                "transport":{"camera_bus":"USB"}, "snapshot_fields":{"role":"not the core's"}},
            "old_remote": {"type_id":"camera.virtual_mot", "role":"old remote", "unavailable":"the publisher does not advertise snapshots; update the publishing computer"},
            "rf": {"type_id": "rf.virtual", "role": "Trap RF", "unavailable": "timeout: snapshot did not answer within 2.0 s"},
            "spare": {"type_id": "camera.virtual_mot", "role": "spare", "unavailable": "does not report its settings"}}));
        assert_eq!(bench["device_transports"], json!({"mot_camera":{"kind":"fabric", "endpoint":endpoint},
            "old_remote":{"kind":"fabric", "endpoint":old_endpoint}}));
        let mut sequencer = board.clone();
        sequencer["type_id"] = json!("sequencer.virtual");
        sequencer["role"] = json!("sequencer");
        sequencer["driver"] = json!({"outside": "PulseGUI"});
        assert_eq!(bench["sequencer"], json!({"sequencer": sequencer}));
        // Publication and later requests reuse exactly the same observation.
        answer(&mut workbench, &mut host, "rf", Ok(json!({"values": {}})));
        let before = snapshot_calls(&calls).len();
        event(&mut workbench, Event::RunSnapshot { run: spec.run.clone(), ticket: 102, wait: true }, &mut host);
        assert_eq!(snapshot_reply(&calls, &spec.run, 102).unwrap().unwrap(), bench);
        host.signals.push(SignalInfo { name: "@logic/camera_measurement/frames".into(), generation: "g1".into(), owner: "camera_measurement".into(),
            published: true, sealed: false, shape: String::new() });
        apply(&mut workbench, &mut host, "start_node", json!({"node": "occupancy"})).unwrap();
        assert_eq!(round(&mut workbench, "occupancy", &mut host), "occupancy#1");
        assert!(!calls.borrow().1.last().unwrap().record_devices);
        assert_eq!(snapshot_calls(&calls).len(), before);

        // The board a run claims, driven by nobody at its Start, is driven by that run.
        for run in ["camera_measurement#1", "occupancy#1"] {
            event(&mut workbench, Event::RunFinished { run: run.into(), outcome: "stopped".into(), error: None, generation: None }, &mut host);
        }
        apply(&mut workbench, &mut host, "stop_node", json!({"node": "occupancy"})).unwrap();
        workbench.device_users().lock().unwrap().clear();
        apply(&mut workbench, &mut host, "start_node", json!({"node": "seamless_scan"})).unwrap();
        let spec = calls.borrow().1.last().cloned().unwrap();
        assert_eq!(spec.run, "seamless_scan#1");
        event(&mut workbench, Event::RunSnapshot { run: spec.run.clone(), ticket: 103, wait: false }, &mut host);
        for (device, _) in snapshot_calls(&calls).into_iter().skip(before) { answer(&mut workbench, &mut host, &device, Ok(json!({}))); }
        let bench = snapshot_reply(&calls, &spec.run, 103).unwrap().unwrap();
        assert_eq!(bench["sequencer"]["sequencer"]["driver"], json!({"run": "seamless_scan#1", "node": "seamless_scan"}));
    }

    #[test]
    fn acquisition_snapshot_is_shared_with_ready_children_and_cancelled_with_waiters() {
        let (mut wb, calls, mut host) = acquisition_pair(false);
        for device in ["mot_camera", "sequencer"] { wb.devices.get_mut(device).unwrap().working_point["snapshot"] = json!(true); }
        assert!(snapshot_calls(&calls).is_empty(), "Start does not read device state");
        event(&mut wb, Event::RunSnapshot { run: "camera_measurement#1".into(), ticket: 101, wait: false }, &mut host);
        assert!(snapshot_reply(&calls, "camera_measurement#1", 101).is_none(), "the child must finish capture before arming and Ready");
        assert_eq!(snapshot_calls(&calls).len(), 2, "the first explicit boundary captures the shared context");
        event(&mut wb, Event::RunSnapshot { run: "seamless_scan#1".into(), ticket: 102, wait: true }, &mut host);
        event(&mut wb, Event::RunSnapshot { run: "camera_measurement#1".into(), ticket: 103, wait: true }, &mut host);
        assert!(snapshot_reply(&calls, "seamless_scan#1", 102).is_none());
        assert!(snapshot_reply(&calls, "camera_measurement#1", 103).is_none());
        assert_eq!(snapshot_calls(&calls).len(), 2, "concurrent parent/child requests join the same capture");
        for (_, ticket) in snapshot_calls(&calls) { event(&mut wb, Event::Answered { ticket, result: Ok(json!({"values": {"configured": true}})) }, &mut host); }
        let record = snapshot_reply(&calls, "camera_measurement#1", 101).unwrap().unwrap();
        assert_eq!(record["context"], "seamless_scan#1");
        assert_eq!(snapshot_reply(&calls, "seamless_scan#1", 102).unwrap().unwrap(), record);
        assert_eq!(snapshot_reply(&calls, "camera_measurement#1", 103).unwrap().unwrap(), record);
        event(&mut wb, Event::RunReady { run: "camera_measurement#1".into() }, &mut host);
        for run in ["camera_measurement#1", "seamless_scan#1"] {
            event(&mut wb, Event::RunSnapshot { run: run.into(), ticket: 104, wait: true }, &mut host);
            assert_eq!(snapshot_reply(&calls, run, 104).unwrap().unwrap(), record);
        }
        assert_eq!(snapshot_calls(&calls).len(), 2, "both publications reuse the same observation");

        for cancelled in ["child", "parent", "finished"] {
            let (mut wb, calls, mut host) = acquisition_pair(false);
            for device in ["mot_camera", "sequencer"] { wb.devices.get_mut(device).unwrap().working_point["snapshot"] = json!(true); }
            event(&mut wb, Event::RunSnapshot { run: "camera_measurement#1".into(), ticket: 201, wait: false }, &mut host);
            event(&mut wb, Event::RunSnapshot { run: "seamless_scan#1".into(), ticket: 202, wait: true }, &mut host);
            if cancelled == "finished" {
                event(&mut wb, Event::RunFinished { run: "seamless_scan#1".into(), outcome: "completed".into(), error: None, generation: None }, &mut host);
            } else {
                let node = if cancelled == "child" { "camera_measurement" } else { "seamless_scan" };
                apply(&mut wb, &mut host, "stop_node", json!({"node": node})).unwrap();
            }
            assert!(snapshot_reply(&calls, "camera_measurement#1", 201).unwrap().is_err(), "{cancelled}: child waiter must wake");
            if cancelled != "child" { assert!(snapshot_reply(&calls, "seamless_scan#1", 202).unwrap().is_err(), "{cancelled}: parent waiter must wake"); }
            for (_, ticket) in snapshot_calls(&calls) { event(&mut wb, Event::Answered { ticket, result: Ok(json!({})) }, &mut host); }
            assert!(snapshot_reply(&calls, "camera_measurement#1", 201).unwrap().is_err(), "late readbacks cannot revive a cancelled waiter");
            assert_eq!(snapshot_reply(&calls, "seamless_scan#1", 202).unwrap().is_ok(), cancelled == "child", "stopping only the child preserves the parent's capture");
        }
    }

    #[test]
    fn acquisition_snapshot_contexts_are_independent_and_a_missed_boundary_is_not_backfilled() {
        let mut catalog = catalog();
        catalog["types"][4]["node"]["acquisition_completion"] = json!("terminal");
        let (_root, mut wb, calls, mut host) = rig("terminal-snapshots", catalog);
        for device in ["mot_camera", "sequencer"] { wb.devices.get_mut(device).unwrap().working_point["snapshot"] = json!(true); }
        add_open_node(&mut wb, &mut host, json!({"type_id": "camera_measurement"}));
        add_open_node(&mut wb, &mut host, json!({"type_id": "seamless_scan", "values": {"acquisition_logic": "camera_measurement"}, "source_signal": "@logic/camera_measurement/frames"}));
        apply(&mut wb, &mut host, "start_node", json!({"node": "seamless_scan"})).unwrap();
        event(&mut wb, Event::RunStarted { run: "seamless_scan#1".into() }, &mut host);
        event(&mut wb, Event::RunAcquire { run: "seamless_scan#1".into(), ticket: 55, node: "camera_measurement".into(), completion: "terminal".into() }, &mut host);
        for (index, run) in ["seamless_scan#1", "camera_measurement#1"].into_iter().enumerate() {
            let before = snapshot_calls(&calls).len();
            event(&mut wb, Event::RunSnapshot { run: run.into(), ticket: 301, wait: false }, &mut host);
            assert_eq!(snapshot_calls(&calls).len(), before + 2, "a terminal acquisition has its own configuration boundary");
            for (_, ticket) in snapshot_calls(&calls).into_iter().skip(before) {
                event(&mut wb, Event::Answered { ticket, result: Ok(json!({"values": {"working_point": index}})) }, &mut host);
            }
            let record = snapshot_reply(&calls, run, 301).unwrap().unwrap();
            assert_eq!(record["context"], run);
            assert_eq!(record["devices"]["mot_camera"]["values"]["working_point"], index);
        }

        for first in ["camera_measurement#1", "seamless_scan#1"] {
            let (mut wb, calls, mut host) = acquisition_pair(false);
            for device in ["mot_camera", "sequencer"] { wb.devices.get_mut(device).unwrap().working_point["snapshot"] = json!(true); }
            event(&mut wb, Event::RunSnapshot { run: first.into(), ticket: 401, wait: true }, &mut host);
            assert_eq!(snapshot_reply(&calls, first, 401).unwrap().unwrap(), Value::Null);
            assert!(snapshot_calls(&calls).is_empty(), "publication must not read hardware or wait indefinitely for a missed boundary");
            event(&mut wb, Event::RunSnapshot { run: "seamless_scan#1".into(), ticket: 402, wait: true }, &mut host);
            assert_eq!(snapshot_reply(&calls, "seamless_scan#1", 402).unwrap().unwrap(), Value::Null);
            assert!(snapshot_calls(&calls).is_empty(), "no capture means no empty apparatus record or later hardware read");
        }
    }

    /// File work a command needs is handed off: no reply until it is done, then applied on the turn.
    #[test]
    fn documents_are_read_and_written_off_the_owner_turn_and_applied_on_it() {
        let (root, mut wb, _calls, mut host) = rig("off-turn", catalog());
        let ask = |wb: &mut Workbench, host: &mut FakeHost, name: &str, params: Value| -> Vec<(u64, Lane, Work)> {
            wb.apply(name, &params, &Origin::Operator, 9, host);
            assert!(wb.take_replies().is_empty(), "{name} answers once its file work is done");
            handed().0
        };
        let done = |wb: &mut Workbench, host: &mut FakeHost, works: Vec<(u64, Lane, Work)>| -> Result<Value, String> {
            for (ticket, _, work) in works { wb.on_event(Event::Answered { ticket, result: work() }, host); }
            wb.take_replies().pop().unwrap().1
        };
        // A save writes the board as it was asked; an edit made meanwhile leaves the board changed.
        let saved = ask(&mut wb, &mut host, "save_layout", json!({"path": "layouts/mine.json"}));
        assert!(saved.len() == 1 && saved[0].1 == Lane::Files && !root.join("layouts/mine.json").exists());
        wb.apply("add_node", &json!({"type_id": "camera_measurement"}), &Origin::Operator, 10, &mut host);
        assert_eq!(done(&mut wb, &mut host, saved).unwrap()["path"], json!(root.join("layouts").join("mine.json")));
        assert!(wb.board.dirty, "the node added while it was written is not in the file");
        assert!(workspace::read_strict(&root.join("layouts/mine.json"), "layout").unwrap()["logic"].as_array().unwrap().is_empty());
        let again = ask(&mut wb, &mut host, "save_layout", json!({"path": "layouts/mine.json"}));
        done(&mut wb, &mut host, again).unwrap();
        assert!(!wb.board.dirty && wb.console_report.0.starts_with("layout saved to"));
        // A read refuses as before, once read.
        let missing = ask(&mut wb, &mut host, "load_apparatus", json!({"path": "nowhere.json"}));
        assert!(done(&mut wb, &mut host, missing).unwrap_err().starts_with("Cannot read"));
        assert_eq!(wb.report.1, "error");
        let read = ask(&mut wb, &mut host, "read_layout", json!({"path": "layouts/mine.json"}));
        assert_eq!(done(&mut wb, &mut host, read).unwrap()["nodes"].as_array().unwrap().len(), 1);
        // The archive is written on its own lane and said when it is.
        let export = ask(&mut wb, &mut host, "export_diagnostics", json!({"data": false}));
        assert!(export.len() == 1 && export[0].1 == Lane::Export);
        let exported = done(&mut wb, &mut host, export).unwrap();
        assert!(std::path::Path::new(exported["path"].as_str().unwrap()).is_file());
        assert!(wb.console_report.0.starts_with("diagnostics exported to"));
    }

    /// The files a draft names are read off the turn at each boundary (a change, a Start): its
    /// row keeps Start offered meanwhile, and a Start waits for its own read.
    #[test]
    fn a_draft_reads_the_files_it_names_off_the_turn_and_a_start_reads_them_again() {
        let mut catalog = catalog();
        catalog["types"].as_array_mut().unwrap().push(json!({"type_id": "player", "kind": "node", "label": "Player",
            "parameters": [{"name": "pulse", "type": "str", "label": "Pulse", "default": ""}],
            "node": {"node_kind": "measurement", "outputs": [], "workspace_resources": [
                {"field": "pulse", "contract": "zlc.pulse/1", "directory": "pulses", "suffixes": [".json"], "argument": "description"}]}}));
        let (root, mut wb, calls, mut host) = rig("draft-files", catalog);
        std::fs::write(root.join("pulses").join("a.json"), b"{}").unwrap();
        let reads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let counted = reads.clone();
        wb.add_resource_resolver("zlc.pulse/", std::sync::Arc::new(move |path: &std::path::Path| {
            counted.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(json!({"read": path}))
        }));
        wb.apply("add_node", &json!({"type_id": "player", "values": {"pulse": "a.json"}}), &Origin::Operator, 1, &mut host);
        wb.on_event(Event::Opened { instance: node_instance("player"), working_point: Value::Null }, &mut host);
        let row = |wb: &Workbench| wb.node_row(wb.node("player").unwrap(), &[], &FakeHost::default());
        assert_eq!(wb.admission(wb.node("player").unwrap(), None, &FakeHost::default()).checking, ["Reading the files the draft names…"]);
        assert_eq!(row(&wb)["can_start"], true, "{}", row(&wb));
        let (works, _) = handed();
        assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), 0, "nothing is read on the turn");
        for (ticket, _, work) in works { wb.on_event(Event::Answered { ticket, result: work() }, &mut host); }
        assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(wb.node("player").unwrap().resources["pulse"]["read"], json!(root.join("pulses").join("a.json")));
        assert!(row(&wb)["issues"].as_array().unwrap().is_empty(), "{}", row(&wb));
        // Start reads the file again, and waits for it.
        wb.apply("start_node", &json!({"node": "player"}), &Origin::Operator, 2, &mut host);
        assert_eq!(wb.take_replies().pop().unwrap().1.unwrap()["phase"], "checking");
        let (works, _) = handed();
        assert_eq!(works.len(), 1);
        for (ticket, _, work) in works { wb.on_event(Event::Answered { ticket, result: work() }, &mut host); }
        assert_eq!(reads.load(std::sync::atomic::Ordering::SeqCst), 2);
        settle(&mut wb, &mut host);
        let spec = calls.borrow().1.last().cloned().unwrap();
        assert_eq!(spec.resources["description"]["read"], json!(root.join("pulses").join("a.json")));
        // A file gone by a Start refuses it with the reason, once read.
        apply(&mut wb, &mut host, "stop_node", json!({"node": "player"})).unwrap();
        event(&mut wb, Event::RunFinished { run: spec.run.clone(), outcome: "stopped".into(), error: None, generation: None }, &mut host);
        std::fs::remove_file(root.join("pulses").join("a.json")).unwrap();
        assert!(apply(&mut wb, &mut host, "start_node", json!({"node": "player"})).is_ok());
        assert_eq!(wb.node("player").unwrap().error.as_deref(), Some("Pulse must be a file in pulses/"));
    }

}
