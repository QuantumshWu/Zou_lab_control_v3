//! The scientific worker: the native Figure documents -- the live board's and
//! the Figure Viewer's (v2's two windows, each its own document). Their panels
//! prepare and present on the process's one bounded worker pool; no
//! interpreter is involved.
use std::{collections::{BTreeMap,BTreeSet,HashSet}, sync::{Arc,Mutex,mpsc}};
use serde_json::{Value,json};
use zlc_core::runtime::{EventIdentity,Read,ReadKind,PublicationKey,Runtime};
use zlc_plot::configuration::resolve::Defaults;
use zlc_plot::document::{error_text,FigureDocument};
use zlc_plot::figure::{read_document,ArchiveSaver};
use zlc_plot::fit::FitEngine;
use zlc_plot::interaction::gesture::InteractionDefaults;
use zlc_plot::projection::Source;
use zlc_plot::render::panel::NativeRendererFactory;
use zlc_plot::session::{EngineFitLayer,SessionServices};
use crate::overlay::LiveOverlays;
use crate::panels::{PanelInput,BindingAuthority};
use crate::derivation::{Derivations,Effect};
use crate::archive::{ArchiveItem,DecodedArchive,MountedArchive};

pub struct Job { pub ticket:u64, pub command: Value, pub inputs: Vec<PanelInput>, pub authorities:BTreeMap<String,BindingAuthority>,
    pub intents:BTreeMap<String,BindingAuthority>, pub archive:Option<Arc<MountedArchive>>,
    /// Which document: 0 the live board's, n Figure Viewer n's.
    pub document: u32,
    pub drawing:Option<Drawing> }

/// Held by a job until it is done, and by each region it changes until that has answered the picture it was drawn on.
pub type Drawing = Arc<Making>;

/// By its drop, tells whoever gave it that all its job makes is made, and why something of that is not.
pub struct Making { failed: Mutex<Option<String>>, made: Box<dyn Fn(Option<String>)+Send+Sync> }

impl Making {
    pub fn new(made: impl Fn(Option<String>)+Send+Sync+'static) -> Drawing { Arc::new(Self { failed: Mutex::default(), made: Box::new(made) }) }
    pub fn failed(&self, why: String) { self.failed.lock().unwrap_or_else(|error| error.into_inner()).get_or_insert(why); }
}

impl Drop for Making {
    fn drop(&mut self) { (self.made)(self.failed.get_mut().unwrap_or_else(|error| error.into_inner()).take()); }
}

pub use zlc_plot::session::RgbaFront as Front;

pub use zlc_plot::host::read::HostRead;

pub struct Completion {
    pub ticket:u64,
    pub document: u32,
    pub request: u64,
    pub target: Option<String>,
    pub authorities: BTreeMap<String,BindingAuthority>,
    pub intents:BTreeMap<String,BindingAuthority>,
    pub action:String,
    pub decision:Option<mpsc::Sender<PresentationDecision>>,
    /// The publication each panel now shows, and the one it was given to show by this job.
    pub shown: Vec<(String,PublicationKey)>,
    pub given: Vec<(String,PublicationKey)>,
    pub cohorts:Vec<Vec<String>>,
    pub imported:Option<DecodedArchive>,
    pub result: Result<(Value, BTreeMap<String, Front>), String>,
}

#[derive(Default)]
pub struct PresentationDecision { pub targets:BTreeSet<String>, pub fronts:BTreeSet<String> }

/// A live panel's region changed (v2 `_route_exact_panel_selection`): its document
/// (None: removed), the signal it was drawn on and the run-time facts of that read
/// (v2 `_selection_context`), for the producer of the signal to read.
pub struct SelectionNote { pub panel: String, pub signal: String, pub selection: Option<Value>, pub context: Value }

/// v2 `_selection_context`: the read's run record device snapshots (one camera's
/// facts spread at the top) and each axis's unit, and the run record itself -- the
/// producer's own account of the run that wrote what was drawn on (a scan's says
/// which port each of its axes is and what it played).
fn selection_context(read: &Read) -> Value {
    let record = &read.anchor().run().metadata;
    let snapshots = record["device_snapshots"].clone();
    let schema = read.schema();
    let units: serde_json::Map<String, Value> = [zlc_core::schema::DomainRole::Repeat, zlc_core::schema::DomainRole::Point, zlc_core::schema::DomainRole::Cell].into_iter()
        .flat_map(|role| schema.domain(role).axes().iter().map(|axis| (axis.id().to_owned(), json!(axis.unit().unwrap_or("1")))).collect::<Vec<_>>()).collect();
    let mut context = json!({"device_snapshots": if snapshots.is_object() { snapshots.clone() } else { json!({}) }, "axis_units": units,
                             "run_record": record});
    if let Some(only) = snapshots.as_object().filter(|items| items.len() == 1).and_then(|items| items.values().next()).and_then(Value::as_object) {
        for (key, value) in only { context[key] = value.clone(); }
    }
    context
}

pub use zlc_plot::host::panels::split_form;

/// What a job comes to beside its answer: what Completion says of it, and what is to be made of it.
#[derive(Default)]
struct Outcome { shown: Vec<(String,PublicationKey)>, given: Vec<(String,PublicationKey)>, cohorts: Vec<Vec<String>>, effects: Vec<Effect> }

struct PendingEffects {effects:Vec<Effect>,intents:BTreeMap<String,BindingAuthority>,authorities:BTreeMap<String,BindingAuthority>,drawing:Option<Drawing>}

/// One document and the reads it holds: the live board's (0) and each Figure Viewer's.
struct Document { figure: FigureDocument<HostRead>, reads: BTreeMap<(Arc<str>,usize),HostRead> }

pub struct Science { documents: BTreeMap<u32, Document>, services: SessionServices, current: u32,
    derivatives: Derivations, derivative_errors:BTreeMap<String,String>, overlays:LiveOverlays, overlay_errors:BTreeMap<String,String>,
    pending:Option<PendingEffects>, report:Arc<dyn Fn(String)+Send+Sync>, selected:Arc<dyn Fn(SelectionNote)+Send+Sync>,
    /// Each history panel's shots held at its last read.
    held:BTreeMap<String,usize> }

impl Science {
    pub fn new(runtime: Runtime, report: Arc<dyn Fn(String)+Send+Sync>, notify:Arc<dyn Fn()+Send+Sync>, selected:Arc<dyn Fn(SelectionNote)+Send+Sync>) -> Self {
        let services = SessionServices { renderers: Arc::new(NativeRendererFactory), fit: Arc::new(EngineFitLayer::new(Arc::new(FitEngine::default()))),
            defaults: Arc::new(Defaults::default()), registry: None, interaction: InteractionDefaults::default() };
        Self { documents: BTreeMap::new(), services, current: 0,
            derivatives: Derivations::new(runtime,report.clone(),notify), derivative_errors: BTreeMap::new(), overlays: LiveOverlays::default(),
            overlay_errors: BTreeMap::new(), pending: None, report, selected, held: BTreeMap::new() }
    }

    pub(crate) fn open(&self, path: &str) -> Result<DecodedArchive,String> {
        // Every entry point (Browse, typed path, refresh, CLI or remote open)
        // resolves a preview to its data before decoding or replacing a figure.
        let path = crate::figure_file::archive_path(std::path::Path::new(path))?;
        let path = path.to_str().ok_or("The figure path is not valid Unicode")?;
        let opened = read_document(path, self.services.fit.clone(), self.services.defaults.clone(), self.services.registry.clone())
            .map_err(|error| error_text(&error))?;
        Ok(DecodedArchive { path: opened.path, info: opened.info, lineage: opened.lineage, items: opened.items.into_iter().map(|item| ArchiveItem {
            key: item.key, plane: item.plane, target: item.target, overlay: item.overlay, overlay_plane: item.overlay_plane }).collect() })
    }

    pub fn execute(&mut self, job: &Job) -> Completion {
        assert!(self.pending.is_none(),"Previous presentation requires its acceptance decision");
        let request = job.command["id"].as_u64().unwrap_or(0);
        if job.command["action"]=="open" {
            let (imported,result)=match self.open(job.command["path"].as_str().unwrap_or("")) {
                Ok(value)=>(Some(value),Ok((Value::Null,BTreeMap::new()))),Err(error)=>(None,Err(error))};
            return Completion {ticket:job.ticket,document:job.document,request,target:None,authorities:job.authorities.clone(),intents:job.intents.clone(),
                action:"open".into(),decision:None,shown:Vec::new(),given:Vec::new(),cohorts:Vec::new(),imported,result};
        }
        if job.command["action"]=="drop_document" {
            // A closed Figure Viewer's document goes, with its sessions and reads.
            // It presents nothing: there is nothing for the window to decide.
            self.documents.remove(&job.document);
            self.current = job.document;
            return Completion {ticket:job.ticket,document:job.document,request,target:None,authorities:BTreeMap::new(),intents:BTreeMap::new(),
                action:"drop_document".into(),decision:None,shown:Vec::new(),given:Vec::new(),cohorts:Vec::new(),imported:None,result:Ok((Value::Null,BTreeMap::new()))};
        }
        self.derivatives.set_published(&job.command["published_outputs"]);
        let action = job.command["action"].as_str().unwrap_or("").to_owned();
        let _whole = crate::trace::span("job.execute",||json!({"job":job.ticket,"action":action}));
        let mut outcome=Outcome::default();
        let result = self.run(job, &mut outcome);
        let Outcome {shown,given,cohorts,effects}=outcome;
        // v2 panel_selection_output_catalog: what a region on each panel's surface would publish.
        let document = self.documents.get(&self.current);
        let catalog = |id: &str| document.and_then(|document| document.figure.session(id))
            .and_then(|session| session.lock().unwrap_or_else(|error| error.into_inner()).selection_subject().ok())
            .map(|subject| zlc_plot::roi::selection_outputs(&subject));
        let result = result.map(|(mut state,fronts)| {
            if let Some(items) = state["panels"].as_array_mut() {
                for item in items {
                    if let Some(outputs) = item["id"].as_str().and_then(catalog) { item["selection_outputs"] = json!(outputs); }
                    if let Some(error) = item["id"].as_str().and_then(|id|self.derivative_errors.get(id).or(self.overlay_errors.get(id))) {item["error"] = json!(error);}
                }
            }
            (state,fronts)
        });
        self.pending=Some(PendingEffects{effects,intents:job.intents.clone(),authorities:job.authorities.clone(),drawing:job.drawing.clone()});
        if matches!(action.as_str(),"close"|"close_panel") && result.is_ok() { if let Some(document) = self.documents.get_mut(&self.current) { document.reads.clear(); } }
        Completion { ticket:job.ticket, document:job.document, request, target:job.command["panel"].as_str().map(str::to_owned),
            authorities:job.authorities.clone(), intents:job.intents.clone(),action,decision:None,
            shown, given, cohorts, imported:None, result }
    }

    fn run(&mut self, job: &Job, outcome: &mut Outcome) -> Result<(Value, BTreeMap<String, Front>), String> {
        self.current = job.document;
        let at = self.current;
        let services = self.services.clone();
        self.documents.entry(at).or_insert_with(|| Document { figure: FigureDocument::new(services, Some(Arc::new(ArchiveSaver))), reads: BTreeMap::new() });
        let binding_span = crate::trace::span("native.inputs",||json!({"job":job.ticket}));
        let mut command = job.command.clone();
        let mut overlays = None;
        if let Some(archive)=&job.archive {
            command["action"]=json!("sync_panels");
            command["reset_document"]=json!(true);
            command["initial_document"]=json!({"path":archive.path()});
            let mut items = BTreeMap::new();
            for item in archive.items() {
                let mut overlay=item.overlay.clone();
                if let Some(read)=archive.overlay_read(item)? {
                    let geometry=overlay.as_ref().ok_or("Measured status has no overlay geometry")?;
                    let status=Source::from_read(&read).map_err(|error|error.to_string())?;
                    overlay=Some(Arc::new(geometry.with_status(Some(Arc::new(status))).map_err(|error|error_text(&error))?));
                }
                items.insert(item.panel.clone(),overlay);
            }
            overlays=Some(items);
        }
        let sync = command["action"] == "sync_panels";
        let mut reads = BTreeMap::new();
        if !job.inputs.is_empty() || sync {
            let mut used = BTreeSet::new();
            let mut inputs = Vec::with_capacity(job.inputs.len());
            for input in &job.inputs {
                inputs.push(json!({"panel":input.panel,"kind":input.kind,"window":input.window,"signal":input.signal.as_ref(),
                    "epoch":input.epoch,"reason":input.reason,"waiting":input.waiting}));
                let Some(source) = &input.read else { continue };
                let key = (input.signal.clone(),match source.kind() {ReadKind::Window(window)=>window.width,_=>0});
                let held = &mut self.documents.get_mut(&at).expect("made").reads;
                if !held.get(&key).is_some_and(|cached|cached.read.same_read(source)) {
                    held.insert(key.clone(),HostRead::new(source.clone())?);
                }
                let mut read = held[&key].clone();
                // A saved Figure keeps the layer it was saved with; a data copy's preview, the one its copy kept.
                if !crate::panels::takes_overlay(&input.kind) {
                    // A kind that takes no chosen overlay: a site image owns the one resolved from this exact read.
                    read.overlay = Some(None);
                    self.overlay_errors.remove(&input.panel);
                } else if job.document != 0 {
                    if let Some(layer) = &input.layer { read.overlay = Some(Some(layer.clone())); }
                } else {
                    // A live image carries its point layer (v2 ImageFrame(snapshot, overlay)).
                    // A point review draws its own candidates.
                    read.overlay = Some(match (&input.layer, self.overlays.layer(&input.panel, source, input.overlay.as_ref())) {
                        (Some(layer), _) => Some(layer.clone()),
                        (None, Ok(layer)) => { self.overlay_errors.remove(&input.panel); layer }
                        (None, Err(error)) => { self.overlay_errors.insert(input.panel.clone(), format!("Overlay: {error}")); None }
                    });
                }
                reads.insert(input.panel.clone(),read);
                used.insert(key);
            }
            if sync {
                self.documents.get_mut(&at).expect("made").reads.retain(|key,_|used.contains(key));
            }
            if sync && job.document == 0 {
                let shown: BTreeSet<&str> = job.inputs.iter().filter(|input| input.read.is_some()).map(|input| input.panel.as_str()).collect();
                self.overlays.retain(|panel| shown.contains(panel));
                self.overlay_errors.retain(|panel, _| shown.contains(panel.as_str()));
            }
            command["inputs"] = json!(inputs);
        }
        drop(binding_span);
        // v2 counts a history by the shots it holds (its window fills as they arrive);
        // a panel inside its update interval keeps the read it shows.
        let kept: BTreeSet<&str> = command["held"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
        for (panel,read) in reads.iter().filter(|(panel, _)| !kept.contains(panel.as_str())) {
            if let ReadKind::Window(window) = read.read.kind() { self.held.insert(panel.clone(), window.entries().len()); }
        }
        let publisher=self.derivatives.publisher(job.authorities.clone());
        let mut execution = {
            let _scientific = crate::trace::span("science.execute",||json!({"job":job.ticket}));
            self.documents.get_mut(&at).expect("made").figure.execute(&command.to_string(), reads, Some(&publisher), overlays).map_err(|error|error_text(&error))?
        };
        if sync {
            let mut groups:Vec<(HashSet<EventIdentity>,Vec<String>)>=Vec::new();
            for (panel,read) in &execution.admitted {
                let roots=read.read.shot_roots();
                if let Some((_,members))=groups.iter_mut().find(|(candidate,_)|*candidate==roots) {members.push(panel.clone());}
                else {groups.push((roots,vec![panel.clone()]));}
            }
            outcome.cohorts=groups.into_iter().map(|(_,members)|members).collect();
        }
        for item in execution.state["panels"].as_array_mut().into_iter().flatten() {
            let Some(count) = item["id"].as_str().and_then(|id| self.held.get(id)) else { continue };
            for axis in item["structure"][1].as_array_mut().into_iter().flatten() {
                if axis[0] == "source index" { axis[1] = json!(count); }
            }
        }
        for (panel,read) in &execution.presented {
            crate::trace::point("job.presented_source",||json!({"job":job.ticket,"panel":panel,"source":crate::trace::key(read.read.key())}));
            outcome.shown.push((panel.clone(),read.read.key().clone()));
        }
        outcome.given.extend(execution.given.iter().map(|(panel,read)|(panel.clone(),read.read.key().clone())));
        for effect in execution.effects {
            if let Effect::Roi{panel,source,..}|Effect::Fit{panel,source,..}=&effect {
                if job.inputs.iter().find(|input|input.panel==*panel).is_some_and(|input|input.signal!=source.read.key().signal) {
                    return Err("ValueError: Scientific plan input differs from its authored signal binding".into());
                }
            }
            outcome.effects.push(effect);
        }
        Ok((execution.state, execution.fronts))
    }

    /// Whether the last job's presentation waits for the window's decision (what it accepted): a job
    /// that presented something does; an opened file's decoding and a dropped document do not.
    pub fn awaits_decision(&self) -> bool { self.pending.is_some() }

    pub fn finish_presentation(&mut self, decision:PresentationDecision) {
        let pending=self.pending.take();
        if let Some(document) = self.documents.get_mut(&self.current) { document.figure.finish_presentation(&decision.targets,&decision.fronts); }
        let Some(pending)=pending else {return};
        for effect in pending.effects {
            let panel=effect.panel().to_owned();
            if !decision.targets.contains(&panel) {continue;}
            if let Effect::Selection{source,selection,..}=effect {
                // The live board's regions only: an opened Figure's data has no producer to set.
                if self.current==0 { (self.selected)(SelectionNote{panel,signal:source.read.key().signal.to_string(),selection,context:selection_context(&source.read)}); }
                continue;
            }
            let authority=if matches!(&effect,Effect::Fit{..}) {
                // A manual/configure result is public only after its complete
                // front accepts, exactly like v2's deferred FitEvent.
                if !decision.fronts.contains(&panel) {continue;}
                pending.authorities.get(&panel).cloned()
            }else{pending.intents.get(&panel).cloned()};
            match self.derivatives.apply(effect,authority,pending.drawing.clone()) {
                Ok(())=>{self.derivative_errors.remove(&panel);},
                Err(error)=>{
                    let said=format!("{panel}: {error}");
                    if let Some(drawing)=&pending.drawing {drawing.failed(said.clone());}
                    (self.report)(said);
                    self.derivative_errors.insert(panel,error);
                },
            }
        }
    }
}

impl Drop for Science {
    fn drop(&mut self) { self.derivatives.clear(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zlc_core::runtime::GenerationId;
    use zlc_core::schema::{DatasetSchema, Domain};
    use zlc_plot::host::fixtures::{event, geometry, image_schema, latest, status_schema};
    use crate::panels::Panels;

    /// One number: no image can be drawn of it.
    fn number() -> Arc<DatasetSchema> {
        let none = Domain::new(vec![1], vec![], vec![]).unwrap();
        DatasetSchema::new(none.clone(), none.clone(), none, image_schema().value().clone()).unwrap()
    }

    /// The worker waits for the window's decision only after a job that presented something: an
    /// opened file's decoding and a dropped document go on without the window.
    #[test]
    fn only_a_presentation_waits_for_the_windows_decision() {
        let mut science = Science::new(Runtime::new(), Arc::new(|_| {}), Arc::new(|| {}), Arc::new(|_| {}));
        let job = |command: Value, document: u32| Job { ticket: 1, command, inputs: Vec::new(), authorities: BTreeMap::new(), intents: BTreeMap::new(), archive: None, document, drawing: None };
        let opened = science.execute(&job(json!({"id": 1, "action": "open", "path": "no such figure.npz"}), 1));
        assert!(opened.result.is_err() && !science.awaits_decision());
        let ready = science.execute(&job(json!({"id": 0, "action": "ready", "dpr": 1.0}), 0));
        assert!(ready.result.is_ok() && science.awaits_decision(), "{:?}", ready.result.err());
        science.finish_presentation(PresentationDecision::default());
        assert!(!science.awaits_decision());
        science.execute(&job(json!({"id": 0, "action": "drop_document"}), 1));
        assert!(!science.awaits_decision());
        // The next job runs without a decision for the last.
        science.execute(&job(json!({"id": 0, "action": "ready", "dpr": 1.0}), 0));
    }

    /// Of a shot the board draws it says what was fitted to it, or that it could not show it. What an edit does with the
    /// shot is not that, and a panel that asks for no fit this version has says nothing.
    #[test]
    fn the_board_says_what_it_fitted_to_a_shot_or_that_it_could_not_show_it() {
        #[derive(Default)]
        struct Said(std::sync::Mutex<Vec<bool>>);
        impl zlc_plot::document::FitPublisher<HostRead> for Said {
            fn publish(&self, _: &str, _: &HostRead, _: BTreeMap<String, zlc_core::store::Snapshot>, _: bool, _: Value) -> Result<(), String> {
                self.0.lock().unwrap().push(true);
                Ok(())
            }
            fn unfitted(&self, _: &str, _: &HostRead) { self.0.lock().unwrap().push(false); }
            fn read(&self, _: &str, _: usize, _: bool) -> Result<Option<HostRead>, String> { Ok(None) }
        }
        // A shot of this layout in a new panel, drawn by the board (0) or by an edit: whether the panel says an error, and
        // what was said of the shot.
        let drawn = |id: u64, kind: &str, schema: Arc<DatasetSchema>, fit: Value| -> (bool, Vec<bool>) {
            let (runtime, said) = (Runtime::new(), Said::default());
            let mut panels = Panels::new();
            panels.add(&runtime, "frames", kind).unwrap();
            let camera = runtime.begin("camera", latest("frames", &schema), json!({})).unwrap();
            runtime.commit(&camera, &event(&schema, "frames", 0, vec![])).unwrap();
            panels.sync_generations(&runtime);
            let targets = json!({"panel-1": {"semantic": {"kind": kind}, "fit": fit}});
            let input = panels.capture(&runtime, &targets, &json!({"panels": [], "plot_kinds": []}), &Default::default()).remove(0);
            let read = HostRead::new(input.read.clone().expect("the board shows it")).unwrap();
            let mut document = FigureDocument::new(crate::pulse_host::services(), None);
            let command = json!({"id": id, "action": "sync_panels", "targets": targets,
                "inputs": [{"panel": "panel-1", "kind": kind, "window": 1, "signal": "frames", "epoch": input.epoch}]});
            let execution = document.execute(&command.to_string(), [("panel-1".to_owned(), read)].into(), Some(&said), None).unwrap();
            (execution.state["panels"][0]["error"].is_string(), said.0.into_inner().unwrap())
        };
        let gaussian = json!({"model": "histogram_gaussian"});
        assert_eq!(drawn(0, "histogram", image_schema(), gaussian.clone()), (false, vec![true]));
        assert_eq!(drawn(0, "histogram", image_schema(), json!({"model": "a model of a later version"})), (false, vec![]));
        assert_eq!(drawn(0, "image", number(), json!({})), (true, vec![false]));
        assert_eq!(drawn(7, "histogram", image_schema(), gaussian), (false, vec![]));
        assert_eq!(drawn(7, "image", number(), json!({})), (true, vec![]));
    }

    /// A fit is there while its panel shows one, from one run of what it reads to the next. Bound by an edit to what it
    /// cannot show, or edited to ask for no fit this version has, the panel has none. Bound back to what its picture has
    /// been of all along, it has it again, though there is nothing new to draw.
    #[test]
    fn a_fit_is_there_while_its_panel_shows_one() {
        let runtime = Runtime::new();
        let mut science = Science::new(runtime.clone(), Arc::new(|said| panic!("{said}")), Arc::new(|| {}), Arc::new(|_| {}));
        let mut panels = Panels::new();
        let run = |owner: &str, signal: &str, schema: Arc<DatasetSchema>| {
            let run = runtime.begin(owner, latest(signal, &schema), json!({})).unwrap();
            runtime.commit(&run, &event(&schema, signal, 0, vec![])).unwrap();
            runtime.seal(&run, json!({})).unwrap();
        };
        run("camera", "frames", image_schema());
        run("counter", "count", number());
        panels.add(&runtime, "frames", "image").unwrap();
        const MODEL: &str = "radial_gaussian_center";
        // A job of the board, bound first to `signal`, and all it presents accepted: whether the panel says an error, and
        // the run its fit then is.
        let mut job = |signal: &str, mut command: Value| -> (bool, Option<GenerationId>) {
            panels.configure(&runtime, "panel-1", &json!({"signal": signal})).unwrap();
            panels.sync_generations(&runtime);
            command["targets"] = json!({"panel-1": {"semantic": {"kind": "image"}, "fit": {"model": MODEL}}});
            let inputs = panels.capture(&runtime, &command["targets"], &json!({"panels": [], "plot_kinds": []}), &Default::default());
            let (state, fronts) = science.execute(&Job { ticket: 1, command, inputs, authorities: panels.authorities(), intents: panels.intent_authorities(),
                archive: None, document: 0, drawing: None }).result.unwrap();
            science.finish_presentation(PresentationDecision { targets: ["panel-1".to_owned()].into(), fronts: fronts.into_keys().collect() });
            (state["panels"][0]["error"].is_string(), runtime.signals().iter().find(|info| info.signal.starts_with("@logic/panel-1/")).map(|info| info.generation.id()))
        };
        let sync = |id: u64| json!({"id": id, "action": "sync_panels"});
        let edit = |model: &str| json!({"id": 9, "action": "configure", "panel": "panel-1", "fit": {"model": model}});
        let first = job("frames", sync(0));
        assert!(matches!(first, (false, Some(_))));
        run("camera", "frames", image_schema());
        let second = job("frames", sync(0));
        assert!(matches!(second, (false, Some(_))) && second != first);
        assert_eq!(job("count", sync(7)), (true, None));
        assert_eq!(job("count", sync(0)), (true, None));
        let back = job("frames", sync(8));
        assert!(matches!(back, (false, Some(_))));
        assert_eq!(job("frames", sync(0)), back, "nothing new is drawn");
        assert_eq!(job("frames", edit("a model of a later version")), (false, None));
        assert!(matches!(job("frames", edit(MODEL)), (false, Some(_))));
    }

    /// A region stands while its panel shows what it reads. A read of another layout that the panel cannot show takes it
    /// away, once; shown again as it was, inside its update interval, the panel neither has it back nor loses the error.
    /// The next picture has it again.
    #[test]
    fn a_region_goes_with_a_read_its_panel_cannot_show() {
        let runtime = Runtime::new();
        let mut panels = Panels::new();
        panels.add(&runtime, "frames", "image").unwrap();
        let mut document = FigureDocument::new(crate::pulse_host::services(), None);
        let all: BTreeSet<String> = ["panel-1".to_owned()].into();
        document.execute(r#"{"id": 0, "action": "ready", "dpr": 1.0}"#, Default::default(), None, None).unwrap();
        document.finish_presentation(&all, &all);
        let targets = json!({"panel-1": {"semantic": {"kind": "image"}, "selectors": [{"kind": "area",
            "value": {"x": [-0.5, 2.5], "y": [-0.5, 1.5]}, "revision": 1, "facet_index": null}]}});
        // The board drawn of what the source has: whether the panel says an error, and what becomes of its region.
        let mut draw = |held: bool| -> (bool, Vec<&'static str>) {
            panels.sync_generations(&runtime);
            let input = panels.capture(&runtime, &targets, &json!({"panels": [], "plot_kinds": []}), &Default::default()).remove(0);
            let read = HostRead::new(input.read.clone().expect("the board shows it")).unwrap();
            let command = json!({"id": 0, "action": "sync_panels", "held": if held { json!(["panel-1"]) } else { json!([]) }, "targets": targets,
                "inputs": [{"panel": "panel-1", "kind": "image", "window": 1, "signal": "frames", "epoch": input.epoch}]});
            let execution = document.execute(&command.to_string(), [("panel-1".to_owned(), read)].into(), None, None).unwrap();
            document.finish_presentation(&all, &execution.fronts.keys().cloned().collect());
            (execution.state["panels"][0]["error"].is_string(), execution.effects.iter().filter_map(|effect| match effect {
                Effect::Roi { .. } => Some("made"), Effect::Remove { output, .. } if output == "roi" => Some("gone"), _ => None }).collect())
        };
        let run = |schema| {
            let run = runtime.begin("camera", latest("frames", &schema), json!({})).unwrap();
            runtime.commit(&run, &event(&schema, "frames", 0, vec![])).unwrap();
            runtime.seal(&run, json!({})).unwrap();
        };
        run(image_schema());
        assert_eq!(draw(false), (false, vec!["made"]));
        run(image_schema());
        assert_eq!(draw(false), (false, vec![]), "it goes on with the next run by itself");
        run(number());
        assert_eq!(draw(false), (true, vec!["gone"]));
        assert_eq!(draw(true), (true, vec![]));
        assert_eq!(draw(false), (true, vec![]));
        run(image_schema());
        assert_eq!(draw(false), (false, vec!["made"]));
    }

    /// The document draws what the board captured: once the camera and its Occupancy have
    /// both ended, every later sync (held or not) shows the same last shot with its rings,
    /// and across a restart the new run's picture comes only with its judgement.
    #[test]
    fn the_document_shows_the_last_judged_shot_steadily_after_stop_and_across_a_restart() {
        let runtime = Runtime::new();
        let (image, status) = (image_schema(), status_schema());
        let mut panels = Panels::new();
        panels.add(&runtime, "frames", "image").unwrap();
        let overlays: BTreeMap<String, String> = [("panel-1".to_owned(), "occupied".to_owned())].into();
        let mut layers = LiveOverlays::default();
        let mut document = FigureDocument::new(crate::pulse_host::services(), None);
        let all: BTreeSet<String> = ["panel-1".to_owned()].into();
        document.execute(r#"{"id": 0, "action": "ready", "dpr": 1.0}"#, Default::default(), None, None).unwrap();
        document.finish_presentation(&all, &all);
        let mut last: Option<Vec<u8>> = None;
        // (image ordinal, its run, whether rings are drawn, whether the pixels changed)
        let mut sync = |held: bool| -> (u64, zlc_core::runtime::GenerationId, bool, bool) {
            panels.sync_generations(&runtime);
            let targets = json!({"panel-1": {"semantic": {"kind": "image"}}});
            let input = panels.capture(&runtime, &targets, &json!({"panels": [], "plot_kinds": []}), &overlays).remove(0);
            let source = input.read.clone().expect("the board shows a picture");
            let mut read = HostRead::new(source.clone()).unwrap();
            let layer = layers.layer("panel-1", &source, input.overlay.as_ref()).unwrap();
            read.overlay = Some(layer.clone());
            let command = json!({"id": 0, "action": "sync_panels", "held": if held { json!(["panel-1"]) } else { json!([]) },
                "inputs": [{"panel": "panel-1", "kind": "image", "window": 1, "signal": "frames", "epoch": input.epoch}], "targets": targets});
            let execution = document.execute(&command.to_string(), [("panel-1".to_owned(), read)].into(), None, None).unwrap();
            assert!(execution.state["panels"][0]["error"].is_null(), "{}", execution.state["panels"][0]["error"]);
            let front = execution.fronts.get("panel-1").map(|front| front.pixels.as_slice().to_vec());
            let changed = front.as_ref().is_some_and(|pixels| last.as_ref() != Some(pixels));
            if let Some(pixels) = front { last = Some(pixels); }
            let fronts: BTreeSet<String> = execution.fronts.keys().cloned().collect();
            document.finish_presentation(&all, &fronts);
            (source.key().ordinal.unwrap(), source.key().generation, input.overlay.is_some() && layer.is_some(), changed)
        };
        use zlc_core::runtime::{DeliveryPolicy, ReadMode, Start};
        let follower = runtime.follow("frames", false, ReadMode::Event, DeliveryPolicy::Latest, Start::Current).unwrap();
        // Occupancy on the camera's next run, which it holds until it is through with it.
        let judges = || {
            let source = follower.next(std::time::Duration::ZERO).unwrap().expect("a run of the camera");
            (runtime.begin_consuming("occupancy", latest("occupied", &status), geometry(), "frames".into(), Some(source.generation()), Some(follower.ticket())).unwrap(), source)
        };
        let camera = runtime.begin("camera", latest("frames", &image), json!({})).unwrap();
        let (occupancy, source) = judges();
        let mut shots = Vec::new();
        for ordinal in 0..3u64 {
            shots.push(runtime.commit(&camera, &event(&image, "frames", ordinal, vec![])).unwrap().publications[0].clone());
            runtime.commit(&occupancy, &event(&status, "occupied", ordinal, vec![shots[ordinal as usize].clone()])).unwrap();
            let (shown, run, rings, _) = sync(false);
            assert_eq!((shown, run, rings), (ordinal, camera.id(), true));
        }
        runtime.seal(&camera, json!({})).unwrap();
        runtime.seal(&occupancy, json!({"status": "completed"})).unwrap();
        drop(source);
        for turn in 0..6 { assert_eq!(sync(turn % 2 == 1), (2, camera.id(), true, false), "stopped turn {turn}"); }
        // Restart: the old picture with its rings stays until the new run's first judgement.
        let next = runtime.begin("camera", latest("frames", &image), json!({})).unwrap();
        let first = runtime.commit(&next, &event(&image, "frames", 0, vec![])).unwrap().publications[0].clone();
        assert_eq!(sync(false), (2, camera.id(), true, false));
        let (occupancy, _source) = judges();
        runtime.commit(&next, &event(&image, "frames", 1, vec![])).unwrap();
        assert_eq!(sync(false), (2, camera.id(), true, false));
        runtime.commit(&occupancy, &event(&status, "occupied", 0, vec![first])).unwrap();
        let (ordinal, run, rings, changed) = sync(false);
        assert_eq!((ordinal, run, rings), (0, next.id(), true));
        assert!(changed);
    }
}
