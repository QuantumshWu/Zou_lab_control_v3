//! Every action a client can take, with its parameter schema, its purpose and
//! whether it only reads. The window and the AI clients submit the same commands
//! through the same queue; nothing either can do is missing from the other's
//! vocabulary.

use std::collections::BTreeMap;
use std::time::Duration;

use schemars::{JsonSchema, Schema, generate::SchemaSettings, transform::RecursiveTransform};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// The plot kinds a live signal can be shown as.
#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum PlotKind { Image, Curve, Histogram, Rolling, FacetGrid, PointMap }

/// Open a saved Figure archive in a Figure Viewer of its own (v2: one window per Figure).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Open {
    /// Path of a ZLC Figure archive (.npz). The window may omit it to ask with a file dialog.
    pub path: Option<String>,
    /// An open Figure Viewer (figure-viewer-<n> from get_state windows) to show it in instead, replacing its Figure.
    pub window: Option<String>,
}

/// Save one panel as an image together with its Figure archive. When the image or the
/// archive is already there nothing is written and the save is refused, naming them,
/// unless `overwrite` says to write over them.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Save {
    /// Panel id (from get_state); omitted saves the document's first panel.
    pub panel: Option<String>,
    /// Image path ending in .png, .pdf or .svg; the paired .npz archive is written beside it.
    pub path: String,
    /// Write over the image and archive when either is already there (otherwise refused).
    pub overwrite: Option<bool>,
}

#[derive(Debug, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Empty {}

/// Add a plot panel of a live signal.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AddPanel {
    /// A signal name from list_signals, e.g. "@logic/camera_measurement/frames" or "@logic/panel-1/roi_frame";
    /// omitted adds a blank panel whose signal is chosen later (configure binding).
    pub signal: Option<String>,
    /// What it is drawn as: image, curve, histogram, rolling (a value per shot, of the last shots), facet_grid (a small curve,
    /// image or histogram for each site or other cell) or point_map (every site coloured by its value, where it stands).
    pub kind: PlotKind,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PanelRef {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
}

/// Save the window's picture.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaveImage {
    /// A .png file; omitted, the window asks (a remote client's goes to today's data folder).
    pub path: Option<String>,
    /// Which window, by its name in get_state windows; omitted, task-console.
    pub window: Option<String>,
}

/// Close one of the instrument's windows, as its × does.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CloseWindow {
    /// Its name in get_state windows (e.g. figure-viewer-2, log:camera).
    pub window: String,
}

/// Show one of the instrument's windows in front; the answer comes once it is on screen (its `windows` then list it visible).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShowWindow {
    /// devices (Devices@Zou lab), task-console (TaskConsole@Zou lab), pulse-editor (PulseGUI@Zou lab), figure-viewer-<n>,
    /// control:<device>, log:<device>, a device's editor slm-editor:<device> (an SLM's) or addressing-editor:<device>
    /// (an addressing card's), whose draft is changed by the device's editor_* commands (device_command), or review:<node>
    /// (a run's open point review); get_state windows lists them.
    pub window: String,
    /// TaskConsole's page to show: monitor or logic.
    pub page: Option<String>,
}

/// One window's picture.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WindowRef {
    /// Which window, by its name in get_state windows; omitted, task-console.
    pub window: Option<String>,
}

/// Close the experiment, as the window's close button does.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CloseExperiment {
    /// Close although the Pulse Editor holds unsaved changes (otherwise refused).
    pub discard_changes: Option<bool>,
}

/// One topic of the operator guide.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GuideTopic {
    /// overview (default), setup, devices, acquisition, pulse, calibration, processing, scan, plot, fit, files,
    /// recipes, lifetime, slm, errors; tools (every tool, with what it is for); or a tool's name (what it takes).
    pub topic: Option<String>,
}

/// A number and its unit, written [number, unit].
#[derive(Debug, Deserialize)]
pub struct Quantity(pub f64, pub String);

impl JsonSchema for Quantity {
    fn inline_schema() -> bool { true }
    fn schema_name() -> std::borrow::Cow<'static, str> { "Quantity".into() }
    /// As a list of either: a client that has no word for "first a number, then a text" makes texts of both.
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        schemars::json_schema!({"type": "array", "items": {"type": ["number", "string"]}, "minItems": 2, "maxItems": 2})
    }
}

/// The longest a wait may last, in seconds.
pub const WAIT_SECONDS: f64 = 1800.0;

/// How long a wait may last: 30 s when nothing is said.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(try_from = "f64")]
pub struct Timeout(pub Duration);

impl Default for Timeout { fn default() -> Self { Self(Duration::from_secs(30)) } }

impl TryFrom<f64> for Timeout {
    type Error = String;
    fn try_from(seconds: f64) -> Result<Self, String> {
        if (0.0..=WAIT_SECONDS).contains(&seconds) { Ok(Self(Duration::from_secs_f64(seconds))) } else { Err(format!("a wait is of 0 to {WAIT_SECONDS} s, not {seconds}")) }
    }
}

impl JsonSchema for Timeout {
    fn inline_schema() -> bool { true }
    fn schema_name() -> std::borrow::Cow<'static, str> { "Timeout".into() }
    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let said = format!("At most this long, in seconds (default {}, at most {WAIT_SECONDS}).", Self::default().0.as_secs());
        schemars::json_schema!({"type": "number", "minimum": 0, "maximum": WAIT_SECONDS, "description": said})
    }
}

/// One step of a JSON path: an object key or a list index.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum PathStep { Key(String), Index(u64) }

/// Wait until a field of a read command's reply equals a value.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WaitFor {
    /// A command that only reads, and at once (get_state, list_signals, get_fit, pulse_state, ...): not one that waits itself.
    pub tool: String,
    /// Its arguments.
    pub arguments: Option<Map<String, Value>>,
    /// The field: object keys and list indices, e.g. ["devices", 0, "state"].
    pub path: Vec<PathStep>,
    /// The value the field must equal.
    #[schemars(extend("type" = ["number", "string", "boolean", "null"]))]
    pub equals: Value,
    pub timeout_seconds: Option<Timeout>,
}

/// Already-decided calls, made in order.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Batch {
    /// 1-16 calls. An argument {"$result": [i, "key", 0, ...]} is that field of call i's reply (an earlier call).
    pub calls: Vec<BatchCall>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BatchCall {
    /// Any command but batch, guide and list_experiments.
    pub tool: String,
    /// What it takes, as in a call of its own; `experiment` may be left out.
    pub arguments: Option<Map<String, Value>>,
    /// Top-level reply fields that must equal these values for the batch to go on. (A wait that timed out or cannot come to its end stops it without this.)
    pub expect: Option<Map<String, Value>>,
}

/// A directory of the workspace.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListFiles {
    /// Workspace-relative (or absolute inside it); default the workspace root.
    pub directory: Option<String>,
    /// First entry (entries are sorted by name).
    pub offset: Option<u64>,
    /// At most this many entries (1-200, default 100).
    pub limit: Option<u64>,
}

/// A file of the workspace.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadFile {
    /// Workspace-relative (or absolute inside it).
    pub path: String,
    /// First byte of the page (text, or a long Figure summary).
    pub offset: Option<u64>,
    /// At most this many bytes (1-32000, default 16000).
    pub limit: Option<u64>,
    /// A Figure archive's one section, by name from section_names.
    pub section: Option<String>,
}

/// A published signal's numbers: a page of them, or all of them in a file.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadSignal {
    /// A signal from list_signals, e.g. "@logic/occupancy/counts".
    pub signal: String,
    /// Refuse unless the signal's latest publication is of this run generation (from a previous read).
    pub generation: Option<String>,
    /// First value of the page, counted through its shape (C order): the next_offset of the page before.
    pub offset: Option<u64>,
    /// At most this many values (1-2000, default 500): whole rows, or a piece of one that is longer.
    pub limit: Option<u64>,
    /// The whole dataset: a finite run's dataset so far, or a monitor's retained history; default the latest publication.
    pub dataset: Option<bool>,
    /// For a program: write all of it to this new .npz file (relative to the workspace, or any folder), and answer what it
    /// is without the numbers.
    pub path: Option<String>,
}

/// What plots can do, before any panel exists.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlotCatalog {
    /// Also each fit model's formula and parameters.
    pub details: Option<bool>,
}

/// Open a pulse the opened Figure's run played in the Pulse Editor.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OpenRecordedPulse {
    /// The played pulse's key, where the open Figures' runs played several (the refusal then lists them).
    pub key: Option<String>,
    /// Replace an unsaved Pulse Editor draft.
    pub discard_changes: Option<bool>,
}

/// A fit request: a catalogue model, optionally a custom expression.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FitTarget {
    /// A model's key from the panel's form.models (get_state {panel}), e.g. "gaussian_offset"; null or "" removes the fit.
    pub model: Option<String>,
    /// Custom model expression when the model accepts one; "" for none.
    pub expression: Option<String>,
    /// Which selector's data the fit reads, when the panel has several.
    pub selector_kind: Option<SelectorKind>,
    /// Parameters held fixed, by name: {"offset": 0.0}.
    pub fixed: Option<Map<String, Value>>,
    /// Starting values by parameter name.
    pub initial: Option<Map<String, Value>>,
    /// Bounds by parameter name: {"sigma": [low, high]}.
    pub bounds: Option<Map<String, Value>>,
    /// Solver options as listed by the model.
    pub options: Option<Map<String, Value>>,
    /// Facet grids: fit every cell, not only the focused one.
    pub fit_all_facets: Option<bool>,
    /// Two-component models: the BIC gain they need to be preferred.
    pub min_bic_gain: Option<f64>,
}

/// Rebind a panel's input.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    /// Signal to read from list_signals.
    pub signal: Option<String>,
    /// How many recent shots it reads (>= 1).
    pub window: Option<u64>,
}

/// How a selector's value is written.
#[derive(JsonSchema)]
#[schemars(inline)]
#[serde(untagged)]
#[expect(dead_code, reason = "the words of a schema; the plot reads the value itself")]
enum SelectorValue {
    Threshold(f64),
    Pair([f64; 2]),
    Area {
        /// [low, high]
        x: [f64; 2],
        /// [low, high]
        y: [f64; 2],
    },
}

/// One selector.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Selector {
    /// Says how `value` is written.
    pub kind: SelectorKind,
    /// x_range: [low, high]; area: {"x": [low, high], "y": [low, high]}; crosshair: [x, y];
    /// threshold: a number. Values are in the panel's data coordinates (its axis units).
    #[schemars(with = "SelectorValue")]
    pub value: Value,
    /// Facet grids: the cell it is in.
    pub facet_index: Option<u64>,
    /// Leave out: the instrument counts.
    pub revision: Option<u64>,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum SelectorKind { XRange, Area, Crosshair, Threshold }

impl SelectorKind {
    pub fn wire(self) -> &'static str {
        match self { SelectorKind::XRange => "x_range", SelectorKind::Area => "area",
                     SelectorKind::Crosshair => "crosshair", SelectorKind::Threshold => "threshold" }
    }
}

/// What is seen of each axis; null: automatic.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Viewport {
    /// [low, high] or null
    pub x: Option<[f64; 2]>,
    /// [low, high] or null
    pub y: Option<[f64; 2]>,
}

/// Change what a panel shows and how. Every field is optional; only given fields change.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Configure {
    /// Panel id from get_state.
    pub panel: String,
    /// What each axis does, by the controls of section "semantic" in the panel's form (get_state {panel}): "kind",
    /// "cell_kind", "reduction", and "fate:<domain>:<axis>" for each data axis: a role ("x", "y", "group", "facet"),
    /// "reduce", "pool" or a scope pin.
    pub semantic: Option<Map<String, Value>>,
    /// How it is drawn, by that form's controls of section "display" (e.g. "colormap", "color_min", "bin_count"), which
    /// lists the choices and bounds.
    pub parameters: Option<Map<String, Value>>,
    /// Its fit; a null model removes it.
    pub fit: Option<FitTarget>,
    /// Panel size preset, one of the form's size_choices (e.g. "2x2").
    pub size: Option<String>,
    /// The signal it shows, or how many shots of it.
    pub binding: Option<Binding>,
    /// All its selectors from now on (those it has are replaced); [] clears them.
    pub selectors: Option<Vec<Selector>>,
    /// The visible range; null resets to automatic limits.
    pub viewport: Option<Option<Viewport>>,
    /// Facet grids: open one cell by index, or null for the overview.
    pub facet_focus: Option<Option<u64>>,
    /// Histogram classifier thresholds as listed in the panel's target.
    pub classifier_thresholds: Option<Vec<Map<String, Value>>>,
}

/// Open one facet cell (or return to the overview).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Focus {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
    /// Cell index, or null for the overview.
    pub index: Option<u64>,
}

/// Move a scoped (pinned) axis to a neighbouring coordinate.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ScopeStep {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
    /// The semantic control name of the scoped fate row.
    pub name: String,
    /// Coordinates to move by (negative goes back).
    pub steps: i64,
}

/// A section of the state.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum StateSection {
    Workspace, Apparatus, Devices, Logic, Board, Panels, Pulse, Viewers, Windows, Share, StopAll, Diagnostics,
}

impl StateSection {
    pub const ALL: [StateSection; 12] = [StateSection::Workspace, StateSection::Apparatus, StateSection::Devices, StateSection::Logic,
        StateSection::Board, StateSection::Panels, StateSection::Pulse, StateSection::Viewers,
        StateSection::Windows, StateSection::Share, StateSection::StopAll, StateSection::Diagnostics];

    /// Its key in the state.
    pub fn key(self) -> String { serde_json::to_value(self).ok().and_then(|name| name.as_str().map(str::to_owned)).unwrap_or_default() }
}

/// Read the instrument's state: of everything a line each, of the sections named all their rows say, of a thing named
/// its row whole.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetState {
    /// This panel's row whole (the board's or an open Figure Viewer's), with its form.
    pub panel: Option<String>,
    /// This logic node's row whole, with its form.
    pub node: Option<String>,
    /// This device's row whole, with its form and its fields'.
    pub device: Option<String>,
    /// These sections, each with all its rows say but their forms: what every device reads, what every node is set to.
    pub sections: Option<Vec<StateSection>>,
}

/// The signals there are, or one of them.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListSignals {
    /// This one alone, whole: its axes too, its newest publication, how many it keeps.
    pub signal: Option<String>,
}

/// Read the accepted fit results of a panel, a page at a time.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetFit {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
    /// First row (facet grids have one row per cell).
    pub offset: Option<u64>,
    /// At most this many rows (1-150, default 100).
    pub limit: Option<u64>,
}

/// Wait until something has happened, or until the timeout.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Wait {
    /// Wait until this signal has data newer than it has now, also of a run still to start; answered at once with
    /// reached false when no more of it comes by itself: what publishes it, or what that is made of, is at rest.
    pub signal: Option<String>,
    /// Wait until this logic node's run is as `until` says: the run it is to have, by a Start or by the source it
    /// follows, else its last. One that has ended otherwise, or asks the operator something, answers at once with
    /// reached false. Refused when it has no run and none was asked for.
    pub node: Option<String>,
    /// completed (default), ready, or request: it asks the operator.
    pub until: Option<RunMilestone>,
    /// This one run (e.g. "calibration#2"), whichever its node has had since; it needs no node beside it.
    pub run: Option<String>,
    pub timeout_seconds: Option<Timeout>,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum RunMilestone { #[default] Completed, Ready, Request }

// ---- Workbench (docs/WORKBENCH_COMMANDS.md §4) ----

/// The plugins' types, or one of them.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListPlugins {
    /// This type alone, whole.
    pub type_id: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceLog {
    /// Device instance id from get_state devices.
    pub device: String,
    /// The newest this many lines (default 100, at most 2000).
    pub lines: Option<u64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct NodeRef {
    /// Logic node id from get_state logic.
    pub node: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ListRuns {
    /// This logic node's alone.
    pub node: Option<String>,
    /// The newest this many (default: all it has).
    pub limit: Option<u64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunRef {
    /// Run id, e.g. "calibration#2".
    pub run: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LayoutFile {
    /// A zlc.console-board file; one named without a folder is in layouts/.
    pub path: String,
}

/// A file; the window may omit it to ask with a file dialog.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OptionalPath {
    /// The file; only the window may omit it, to ask with a file dialog.
    pub path: Option<String>,
}

/// Save the apparatus draft. A file this window did not read in full (it could not, or it left
/// entries or settings out) is replaced only when `replace_unread` says so; else save under another name.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SaveApparatus {
    /// A zlc.installation file; the window may omit it to ask with a file dialog.
    pub path: Option<String>,
    /// Replace the apparatus file this window did not read in full (what it left out is lost).
    pub replace_unread: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RecipeName {
    /// This recipe alone, with its parameters and their defaults; omitted, every recipe in short.
    pub name: Option<String>,
}

/// Add a device to the apparatus draft (it opens at apply_devices).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AddDevice {
    /// A device type from list_plugins.
    pub type_id: String,
    /// Any text without surrounding space or `/` (v2); minted from the family when omitted.
    pub instance_id: Option<String>,
    /// Display name; the instance id when omitted.
    pub role: Option<String>,
    /// Init settings by field name; the rest take their defaults.
    pub parameters: Option<Map<String, Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceRef {
    /// Device instance id from get_state devices.
    pub device: String,
}

/// Change a draft device: its name, type (settings reset) or settings.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditDevice {
    /// Device instance id from get_state devices.
    pub device: String,
    /// The name it is shown by.
    pub role: Option<String>,
    /// Another device type (list_plugins); its settings are then that type's defaults.
    pub type_id: Option<String>,
    /// Changed settings only.
    pub parameters: Option<Map<String, Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SimulationValues {
    /// Changed simulation world settings (apparatus.simulation; v2 kept them in the apparatus file).
    pub values: Map<String, Value>,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum Template { Virtual, Hardware }

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct UseTemplate {
    /// virtual: every simulated device type; hardware: every real one.
    pub template: Template,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Discovered {
    /// An id from apparatus.discovered.
    pub instance_id: String,
}

/// Read an open device's tunable fields.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ReadDevice {
    /// Device instance id from get_state devices.
    pub device: String,
    /// Read these fields in another spelling of their unit from now on (field -> unit,
    /// one of the field's `units`; "" = its own unit again).
    pub units: Option<BTreeMap<String, String>>,
    /// The operator picked these units: the apparatus keeps them (saved with it), and the
    /// device's recorded state and its scan axes use them too.
    pub keep: Option<bool>,
    /// false: from what the device last said, its instrument not asked again (another unit of a
    /// reading at hand). Every field is read from the instrument otherwise, however long it takes.
    pub reread: Option<bool>,
    /// true: a window's own reading, not the operator's Refresh. An instrument that takes longer
    /// than a second to read is not read again: its fields stand as they were last read or set.
    pub unasked: Option<bool>,
}

/// Apply one Device Control field to an open device.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TuneDevice {
    /// Device instance id from get_state devices.
    pub device: String,
    /// A field name from the device's fields (read_device).
    pub field: String,
    /// What to set it to: a number, one of its choices, true or false, as the field's kind has it.
    #[schemars(extend("type" = ["number", "string", "boolean"]))]
    pub value: Value,
    /// The unit the value is written in (the field's own when omitted); the readback is in it too.
    pub unit: Option<String>,
}

/// Ask an open device: a command of its own that only reads, or which commands it has.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceQuery {
    /// Device instance id from get_state devices.
    pub device: String,
    /// One of its commands that only reads (a stage's status, an SLM's editor_state). Left out: every command it has, with
    /// what each does and the arguments it takes.
    pub command: Option<String>,
    /// What that command takes, by name.
    pub arguments: Option<Map<String, Value>>,
}

/// Run one of an open device's own commands.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceCommand {
    /// Device instance id from get_state devices.
    pub device: String,
    /// One of its commands (device_query {device} lists them).
    pub command: String,
    /// What that command takes, by name.
    pub arguments: Option<Map<String, Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DeviceRisk {
    /// Device instance id from get_state devices.
    pub device: String,
    /// true: its live-safe fields may be tuned while a run holds it; false: no longer.
    pub accepted: bool,
}

/// A serial port a device's open or search could not open (get_state devices[].unopened_ports).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DevicePort {
    /// Device instance id from get_state devices.
    pub device: String,
    /// The port of one of that device's unopened_ports (COM10).
    pub port: String,
}

/// Remote on or off for one open device (v2's Device Manager switch).
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PublishDevice {
    /// Device instance id from get_state devices.
    pub device: String,
    /// true: hand it to another bench computer; false: take it back.
    pub published: bool,
}

/// The operator's answer to one browser asking to watch.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ShareDecide {
    /// A browser id from get_state share.clients.
    pub client: String,
    /// true: Allow (it sees the window); false: Reject, or Disconnect a connected one.
    pub allow: bool,
}

/// Add a stopped logic node to the board, or a processor to an opened Figure.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AddNode {
    /// A node type from list_plugins.
    pub type_id: String,
    /// Minted from the type when omitted (occupancy, occupancy2, ...).
    pub node_id: Option<String>,
    /// What the window calls it (the type's label when omitted).
    pub name: Option<String>,
    /// Authoring values by field name (list_plugins {type_id}: parameters); the others keep their defaults.
    pub values: Option<Map<String, Value>>,
    /// The signal it reads (list_signals). One of an opened Figure's (@figure/...) makes it that Figure Viewer's,
    /// which runs only processors that need nothing but data.
    pub source_signal: Option<String>,
    /// Device argument -> device instance id.
    pub device_keys: Option<Map<String, Value>>,
    /// Its input files by name: a path, or a list of {path, frames} for frame claims.
    pub artifact_inputs: Option<Map<String, Value>>,
    /// Whether Start opens the node's declared preview panels.
    pub auto_preview: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenameNode {
    /// Logic node id from get_state logic.
    pub node: String,
    /// What the window calls it from now on.
    pub name: String,
}

/// Change a node's draft; only given fields change. A running node keeps its configuration.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EditNode {
    /// Logic node id from get_state logic.
    pub node: String,
    /// Changed authoring values by field name (the controls of its form: get_state {node}).
    pub values: Option<Map<String, Value>>,
    /// The signal it reads, one of its form's source_choices.
    pub source_signal: Option<String>,
    /// Changed device arguments -> device instance ids (its form's device_choices).
    pub device_keys: Option<Map<String, Value>>,
    /// Changed artifact inputs: a path, or a list of {path, frames} for frame claims.
    pub artifact_inputs: Option<Map<String, Value>>,
    /// Whether Start opens the node's declared preview panels.
    pub auto_preview: Option<bool>,
    /// Refuse if the draft changed since this revision (get_state draft_revision).
    pub expected_draft_revision: Option<u64>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StartNode {
    /// Logic node id from get_state logic.
    pub node: String,
    /// Refuse if the draft changed since this revision.
    pub expected_draft_revision: Option<u64>,
}

/// Answer a running node's operator request.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AnswerRequest {
    /// Logic node id from get_state logic.
    pub node: String,
    /// The request id from its run.request.
    pub request: String,
    /// The request's fields; null cancels the request (the run stops).
    pub response: Option<Map<String, Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct OrderPanels {
    /// Panel ids in their new order; ids left out follow in their current order.
    pub order: Vec<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RenamePanel {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
    /// The panel name; null or "" returns to the automatic name.
    pub title: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PanelInterval {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
    /// 100, 200, 400 or 800.
    pub interval_ms: u64,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PanelOverlay {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
    /// A judgement of the panel's form.overlay_tree (get_state {panel}), e.g.
    /// "@logic/occupancy/occupied"; null or "" draws no rings.
    pub signal: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PublishOutputs {
    /// Panel id from get_state, e.g. "panel-2".
    pub panel: String,
    /// ROI/fit output name -> whether the panel publishes it as @logic/<panel>/<name>.
    pub outputs: BTreeMap<String, bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SetBoard {
    /// Pause live display (acquisition continues).
    pub paused: Option<bool>,
    /// Plot gestures (selectors, zoom, pan) on or off.
    pub selectors: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoadLayout {
    /// A zlc.console-board file; the window may omit it to ask with a file dialog.
    pub path: Option<String>,
    /// Stop running nodes first instead of refusing.
    pub stop_running: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ClearBoard {
    /// Stop running nodes first instead of refusing.
    pub stop_running: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RunRecipe {
    /// A recipe from list_recipes.
    pub name: String,
    /// Recipe parameters by name (list_recipes {name} shows them with defaults).
    pub parameters: Option<Map<String, Value>>,
    /// Start its nodes once loaded (default true).
    pub start: Option<bool>,
}

// ---------------------------------------------------------------- pulse
/// A pulse document by path.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseDocument {
    /// A zlc.pulse document, with its .json; one named without a folder is in pulses/.
    pub document: String,
}

/// Play a pulse document on the attached board.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseRun {
    /// A zlc.pulse document, with its .json; one named without a folder is in pulses/.
    pub document: String,
    /// API field id (pulse_describe) -> [number, unit]; converted exactly into the field's own unit.
    pub api_values: Option<BTreeMap<String, Quantity>>,
    /// Complete Pulse runs (0: until pulse_stop); default 1.
    pub run_repeats: Option<u64>,
    /// Scan-table sweeps; 1 without a table.
    pub scan_repeats: Option<u64>,
    /// A table the board plays: these scan slots (no other slot streams), each row run_repeats times.
    pub scan: Option<PulseScanTable>,
    /// A run-scoped native scan plan; mutually exclusive with an explicit scan table.
    pub scan_plan: Option<PulseScanPlan>,
    /// A run's two-step play: `load` puts the document on the board without firing (no command_id);
    /// `fire` then fires what that load left there (repeats only). Default: both at once.
    pub stage: Option<String>,
}

/// A scan table for the board: rows in the fields' own units, in this field order.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseScanTable {
    /// Field ids (pulse_describe scan_fields) the table drives.
    pub fields: Vec<String>,
    /// One row per point, one value per field.
    pub rows: Vec<Vec<f64>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseScanPlan {
    /// Opaque handle returned by this run's native scan prepare operation.
    pub handle: String,
    /// The host point whose linked pulse coordinates accompany this inner table.
    pub outer_index: usize,
}

/// The Pulse ticks a scan plan schedules, compiled for the attached board.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseEstimate {
    /// A zlc.pulse document, with its .json; one named without a folder is in pulses/.
    pub document: String,
    /// One API timing combination per entry (field id -> [number, unit]); at most 256; none: the authored values.
    pub api_points: Option<Vec<BTreeMap<String, Quantity>>>,
    /// The plan's board axes: these scan slots, each with its values; the table is their cartesian product.
    pub scan: Option<PulseScanAxes>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseScanAxes {
    /// Field ids (pulse_describe scan_fields).
    pub fields: Vec<String>,
    /// Per field, its values in the field's own unit.
    pub columns: Vec<Vec<f64>>,
}

/// How much recent data is kept for a diagnostics archive.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SetDiagnostics {
    /// The memory the data of recent publications is kept within, in MiB; 0 keeps none.
    pub budget_mib: u64,
}

/// Write the diagnostics archive.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExportDiagnostics {
    /// Carry the kept data of recent publications too (default true); false writes the records alone.
    #[serde(default)]
    pub data: Option<bool>,
}

/// What the board plays on one trigger lane.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseSchedule {
    /// A raw digital lane of the board (ch11), or a port's key.
    pub lane: String,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseWait {
    /// The command_id pulse_run or pulse_fire answered: the board's last.
    pub command_id: u32,
    pub timeout_seconds: Option<Timeout>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseOpen {
    /// A zlc.pulse document, with its .json; one named without a folder is in pulses/. The window may omit it to ask with a file dialog.
    pub path: Option<String>,
    /// Replace unsaved changes (otherwise refused).
    pub discard_changes: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseSave {
    /// Where to save (.json; without a folder: in pulses/); omitted saves to the open file's path (the window asks when there is none).
    pub path: Option<String>,
    /// The window asks where, whatever the open file's path.
    pub save_as: Option<bool>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseDiscard {
    /// Replace unsaved changes (otherwise refused).
    pub discard_changes: Option<bool>,
}

/// The names a field takes, each with the arguments that go with it: what is let through, the schema's `enum` and its
/// words are this one list.
macro_rules! names {
    ($field:ident: $($name:ident $($with:literal)?),+ $(,)?) => {
        #[allow(non_camel_case_types)]
        #[derive(Debug, Deserialize)]
        pub enum $field { $($name),+ }

        impl JsonSchema for $field {
            fn inline_schema() -> bool { true }
            fn schema_name() -> std::borrow::Cow<'static, str> { stringify!($field).into() }
            fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
                let said = [$(concat!(stringify!($name), $(" {", $with, "}")?)),+].join(" | ");
                schemars::json_schema!({"type": "string", "enum": [$(stringify!($name)),+], "description": said})
            }
        }
    };
}

names! { PulseEditName:
    period_name "period_id,name", duration "period_id,value,unit", digital "period_id,port_key,high",
    analog "period_id,port_key,mode: edge|ramp|hold,value", delay "port_key,value,unit",
    binding "field_kind: duration|analog|delay|bracket_count, period_id|bracket_id, port_key, scan, source: default|api|config",
    config_binding "field_id,key", bracket "bracket_id,start,end,count", bracket_add "start,end,count",
    bracket_name "bracket_id,name", bracket_remove "bracket_id",
    period_add "before_item: [period|bracket, id] or null", spacer_add "before_item", period_remove "period_id",
    remove_items "items", reorder "order: every [kind, id] item", run_repeats "repeats", scan_repeats "repeats",
    document_name "name", visible_ports "ports: [port keys] or null", fill_port "port_key", clear_port "port_key",
    port_label "port_key,label",
}

/// What the arguments of an edit are, in pulse_edit and wherever else one is made: a text for each.
mod says {
    pub const PERIOD: &str = "The period, by its id in pulse_state, e.g. \"period1\".";
    pub const VALUE: &str = "duration, delay: in `unit`, a delay also below 0; analog: a whole-number code within the output's signed_range (pulse_state ports). A number, or its digits as text.";
    pub const UNIT: &str = "Of `value`: ns, us, ms or s.";
    pub const PORT: &str = "The output, by its key in pulse_state ports, e.g. \"probe\".";
    pub const HIGH: &str = "The output's level in that period: true high, false low.";
    pub const MODE: &str = "edge: at `value` from the period's start; ramp: in a straight line to `value` at its end; hold: as it was before (no value).";
    pub const FIELD_KIND: &str = "Which field: a period's duration, an output's level in a period (analog), an output's delay, or how often a bracket repeats (bracket_count).";
    pub const BRACKET: &str = "The bracket, by its id in pulse_state, e.g. \"bracket1\".";
    pub const SCAN: &str = "Whether the scan table gives the field its values (a bracket_count takes none).";
    pub const SOURCE: &str = "Where the field's value comes from: default (as set here), api (pulse_run's api_values) or config (the value file).";
    pub const FIELD: &str = "The bound field, by its field_id in pulse_state bindings, e.g. \"duration:period1\".";
    pub const KEY: &str = "The name in the value file (pulse_config) that the field takes; \"\" for none.";
    pub const START: &str = "The first period it repeats, by its id; null: none yet, it stands after the pulse's last period, which `end` names.";
    pub const END: &str = "The last period it repeats, by its id; null: none yet, it stands before the pulse's first period, which `start` names.";
    pub const COUNT: &str = "How often it repeats, at least 1.";
    pub const BEFORE: &str = "The item it goes before, as in pulse_state order: [\"period\", \"period2\"] or [\"bracket\", \"bracket1:start\"]; null: at the end.";
    pub const ORDER: &str = "Every item of pulse_state order, in the new order.";
    pub const PORTS: &str = "The outputs the editor shows, by their keys; null: all.";
}

/// One authoring edit.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseEdit {
    pub edit: PulseEditName,
    #[schemars(description = says::PERIOD)]
    pub period_id: Option<String>,
    /// The new name, of the period, the bracket or the pulse.
    pub name: Option<String>,
    #[schemars(description = says::VALUE, extend("type" = ["number", "string", "null"]))]
    pub value: Option<Value>,
    #[schemars(description = says::UNIT)]
    pub unit: Option<String>,
    #[schemars(description = says::PORT)]
    pub port_key: Option<String>,
    #[schemars(description = says::HIGH)]
    pub high: Option<bool>,
    #[schemars(description = says::MODE)]
    pub mode: Option<String>,
    #[schemars(description = says::FIELD_KIND)]
    pub field_kind: Option<String>,
    #[schemars(description = says::BRACKET)]
    pub bracket_id: Option<String>,
    #[schemars(description = says::SCAN)]
    pub scan: Option<bool>,
    #[schemars(description = says::SOURCE)]
    pub source: Option<String>,
    #[schemars(description = says::FIELD)]
    pub field_id: Option<String>,
    #[schemars(description = says::KEY)]
    pub key: Option<String>,
    #[schemars(description = says::START)]
    pub start: Option<String>,
    #[schemars(description = says::END)]
    pub end: Option<String>,
    #[schemars(description = says::COUNT)]
    pub count: Option<u64>,
    #[schemars(description = says::BEFORE)]
    pub before_item: Option<[String; 2]>,
    /// What to remove, as in pulse_state order; ["component", id] is a whole subpulse.
    pub items: Option<Vec<[String; 2]>>,
    #[schemars(description = says::ORDER)]
    pub order: Option<Vec<[String; 2]>>,
    /// run_repeats: how often a run plays the pulse; scan_repeats: how often it goes through the scan table; 0: until Stop.
    pub repeats: Option<u64>,
    #[schemars(description = says::PORTS)]
    pub ports: Option<Vec<String>>,
    /// The output's new name.
    pub label: Option<String>,
}

names! { PulseScanName:
    template "kind: columns|grid", edit_source "source", load_program "path", run, load_array "path: .npy/.csv/.txt",
    save_array "path?: .npy", clear, repeats "repeats: 0 = until Stop",
}

/// The Scan page.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseScan {
    pub op: PulseScanName,
    /// columns: the fields go on together, a value each per point; grid: every combination of their values.
    pub kind: Option<String>,
    /// The whole Python text that makes `scan_table`, {field_id: its values, in its own unit}; op template writes one to start from.
    pub source: Option<String>,
    /// The file, from the workspace's root: a Python text to load, a table to load or, as .npy, to save.
    pub path: Option<String>,
    /// How often a run goes through the table; 0: until Stop.
    pub repeats: Option<u64>,
}

names! { PulseConfigName:
    edit "rows: [[name, value, unit], ...]", new, load "path", refresh, unload, save "path?", mode "enabled", binding "field_id,key",
}

/// The Value Config page.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseConfig {
    pub op: PulseConfigName,
    /// Every value the file is to hold: [name, value, unit] each, the name an identifier, e.g. ["hold_time", 1.5, "ms"].
    #[schemars(extend("type" = ["array", "null"], "items" = {"type": "array", "items": {"type": ["string", "number"]}}))]
    pub rows: Option<Value>,
    /// The value file (.json), from the workspace's root; save without it writes the one that is open.
    pub path: Option<String>,
    /// true: the fields bound to config take the loaded file's values; false: what the pulse says.
    pub enabled: Option<bool>,
    #[schemars(description = says::FIELD)]
    pub field_id: Option<String>,
    #[schemars(description = says::KEY)]
    pub key: Option<String>,
    /// Drop unsaved values (otherwise refused).
    pub discard_changes: Option<bool>,
    /// save: the window asks where, whatever the draft's path.
    pub save_as: Option<bool>,
}

names! { PulseSubpulseName:
    select "component_id (\"\" = the independent file draft)", source "component_id, source: default|config, path", open_source "component_id",
    new, open "path", save "path?", save_as "path", insert "before_item?", insert_file "path, before_item?", group "items",
    ungroup "component_id", remove "component_id", rename "name, component_id?", edit "edit, and what that takes in pulse_edit",
}

/// The Subpulse Config page and grouping on Edit.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseSubpulse {
    pub op: PulseSubpulseName,
    /// The subpulse, by its id in pulse_state components, e.g. "component1"; for edit and rename, omitted: the selected one.
    pub component_id: Option<String>,
    /// op source: default (what the pulse holds of it) or config (its file, `path`); in an edit, binding's: default, api or config.
    pub source: Option<String>,
    /// The subpulse's file (.json), from the workspace's root; save without it writes the one it has.
    pub path: Option<String>,
    #[schemars(description = says::BEFORE)]
    pub before_item: Option<[String; 2]>,
    /// Items as in pulse_state order. group: neighbours, a bracket with both its ends and all it holds; in an edit, what to remove.
    pub items: Option<Vec<[String; 2]>>,
    /// The new name: the subpulse's, or in an edit the period's or bracket's.
    pub name: Option<String>,
    /// Drop unsaved changes of the file that is open (otherwise refused).
    pub discard_changes: Option<bool>,
    /// source: the window asks for the file.
    pub browse: Option<bool>,
    /// edit: one of pulse_edit's.
    pub edit: Option<PulseEditName>,
    #[schemars(description = says::PERIOD)]
    pub period_id: Option<String>,
    #[schemars(description = says::VALUE, extend("type" = ["number", "string", "null"]))]
    pub value: Option<Value>,
    #[schemars(description = says::UNIT)]
    pub unit: Option<String>,
    #[schemars(description = says::PORT)]
    pub port_key: Option<String>,
    #[schemars(description = says::HIGH)]
    pub high: Option<bool>,
    #[schemars(description = says::MODE)]
    pub mode: Option<String>,
    #[schemars(description = says::FIELD_KIND)]
    pub field_kind: Option<String>,
    #[schemars(description = says::BRACKET)]
    pub bracket_id: Option<String>,
    #[schemars(description = says::SCAN)]
    pub scan: Option<bool>,
    #[schemars(description = says::FIELD)]
    pub field_id: Option<String>,
    #[schemars(description = says::KEY)]
    pub key: Option<String>,
    #[schemars(description = says::START)]
    pub start: Option<String>,
    #[schemars(description = says::END)]
    pub end: Option<String>,
    #[schemars(description = says::COUNT)]
    pub count: Option<u64>,
    #[schemars(description = says::ORDER)]
    pub order: Option<Vec<[String; 2]>>,
    #[schemars(description = says::PORTS)]
    pub ports: Option<Vec<String>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseTarget {
    /// The Target page's records: [{key, kind: digital|dac, signal, endpoints, clock_key, clock_endpoint}].
    pub records: Vec<Map<String, Value>>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulsePreview {
    /// Draw every output, not only those that switch.
    pub include_off: Option<bool>,
    /// A panel preset ("1x2", ...) or null to let the content choose.
    pub size: Option<String>,
    /// Allow drag/zoom gestures on the preview.
    pub selectors: Option<bool>,
    /// Save the preview as PNG (beside the pulse when no path is given).
    pub save: Option<bool>,
    /// The .png to save, from the workspace's root.
    pub path: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulsePage {
    /// Edit | Preview | Scan | Value Config | Subpulse Config | Target
    pub page: String,
}

#[derive(Clone, Copy, Debug, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
#[schemars(inline)]
pub enum PulseConnection { Virtual, Remote, Offline }

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseConnect {
    /// virtual: the simulated board; remote: the pulse server at `endpoint`; offline: none.
    pub mode: PulseConnection,
    /// host:port of a pulse server (remote only).
    pub endpoint: Option<String>,
}

#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PulseStep {
    /// Scan points to move from the held one (-1 back, 1 forward).
    pub delta: i64,
}

/// The argument that names the program a call is for, its number (`list_experiments`); the program never sees it.
pub const EXPERIMENT: &str = "experiment";

/// Who answers a command.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answered {
    /// The program, through its door (door.rs).
    Program,
    /// `zlc-mcp`, by calls of the program (compose.rs).
    Calls,
    /// `zlc-mcp`, whichever program runs, or none (mcp.rs).
    Entry,
}

/// What a command is, for every client.
pub struct CommandSpec {
    pub name: &'static str,
    /// One line: what it does and when to use it.
    pub summary: &'static str,
    /// Only reads: all that an AI client that may only look can call.
    pub read_only: bool,
    /// Answered from instrument state without entering the work queue.
    pub query: bool,
    pub answered: Answered,
    schema: fn() -> Value,
    validate: fn(&Value) -> Result<(), String>,
}

impl CommandSpec {
    /// The command as a client's model reads it.
    pub fn tool(&self) -> Value {
        let mut schema = (self.schema)();
        if self.answered != Answered::Entry {
            schema["properties"][EXPERIMENT] = json!({"type": "integer", "description": "Which ZLC: its number in list_experiments. Needed even if only one runs."});
            if schema["required"].is_null() { schema["required"] = json!([]); }
            schema["required"].as_array_mut().expect("a list").push(json!(EXPERIMENT));
        }
        json!({"name": self.name, "description": self.summary, "inputSchema": schema, "annotations": {"readOnlyHint": self.read_only}})
    }
    pub fn validate(&self, params: &Value) -> Result<(), String> { (self.validate)(params) }
    /// Whether its reply is waited for by itself: it takes how long at most.
    pub fn waits(&self) -> bool { !(self.schema)()["properties"]["timeout_seconds"].is_null() }
    /// A client's arguments as what the command takes.
    pub fn read<T: DeserializeOwned>(&self, arguments: Value) -> Result<T, String> { serde_json::from_value(arguments).map_err(|error| self.refused(error)) }
    /// Why a client's arguments are refused, and where it stands what the command takes: not every client shows its model the schema.
    pub fn refused(&self, error: impl std::fmt::Display) -> String { format!("invalid arguments for {0}: {error} (guide {{topic: \"{0}\"}} says what it takes)", self.name) }
}

/// What a command takes; what it is for, its `summary` says. How a number is kept here (`format`: "uint64") is no
/// word of JSON Schema and nothing a client can use.
fn schema<T: JsonSchema>() -> Value {
    let settings = SchemaSettings::default().with(|settings| settings.meta_schema = None).with_transform(RecursiveTransform(|schema: &mut Schema| { schema.remove("format"); }));
    let mut value = serde_json::to_value(settings.into_generator().into_root_schema_for::<T>()).expect("schema serializes");
    if let Some(object) = value.as_object_mut() { for said in ["title", "description"] { object.remove(said); } }
    value
}

fn check<T: for<'de> Deserialize<'de>>(params: &Value) -> Result<(), String> {
    T::deserialize(params).map(|_| ()).map_err(|error| error.to_string())
}

macro_rules! command {
    ($name:literal, $ty:ty, read, $query:literal, $summary:literal) => {
        CommandSpec { name: $name, summary: $summary, read_only: true, query: $query, answered: Answered::Program, schema: schema::<$ty>, validate: check::<$ty> }
    };
    ($name:literal, $ty:ty, control, $query:literal, $summary:literal) => {
        CommandSpec { name: $name, summary: $summary, read_only: false, query: $query, answered: Answered::Program, schema: schema::<$ty>, validate: check::<$ty> }
    };
    ($answered:ident $name:literal, $ty:ty, $read:literal, $summary:literal) => {
        CommandSpec { name: $name, summary: $summary, read_only: $read, query: true, answered: Answered::$answered, schema: schema::<$ty>, validate: check::<$ty> }
    };
}

/// The catalogue, in the order a reader learns it.
pub static COMMANDS: &[CommandSpec] = &[
    command!(Entry "guide", GuideTopic, true,
        "How things are done here, by topic (start with overview); with a tool's name as the topic, what that tool takes. Changes nothing."),
    command!(Entry "list_experiments", Empty, true,
        "The programs of this ZLC running on this computer: `experiment` (its number), kind, workspace, whether clients may operate it or only look, calls in flight, seconds since it last answered one. \
        Starts nothing. Every other tool but guide takes that number as `experiment`: the program the call is for."),
    command!("get_state", GetState, read, true,
        "What the instrument is and does now. Without arguments a line for each device, logic node (with its latest run) and panel: what it is and how it stands, what is not said being none or no; and the board, the pulse board, Figure Viewers, windows. \
        Name sections for all their rows say: what each device field reads, each node's and panel's settings. \
        Name a node, device or panel for its whole row with its form: every setting it takes, with the choices, units and limits."),
    command!("get_panel_image", PanelRef, read, true,
        "The panel's picture as a PNG, exactly the pixels the window shows, drawn with all the data there is when you ask, and which publication of its signal it shows. \
        `pulse-preview` is the pulse open in the Pulse Editor, drawn as its Preview page draws it (no page need be shown)."),
    command!("get_window_image", WindowRef, read, false,
        "One window as it is on screen (its view, open dialog and every plot) as a PNG, without saving a file."),
    command!("save_image", SaveImage, control, false,
        "Save image…: one window as it is on screen (its view, controls and every plot) as a PNG; the reply also carries the image."),
    command!("close_window", CloseWindow, control, false,
        "Close a window as its × does: a Figure Viewer drops its Figure, a control or the Pulse Editor hides, a log ends, an SLM's or addressing card's editor ends with its draft, \
        a point review is rejected, which stops its run. Devices and TaskConsole close with the program (close_experiment)."),
    command!("read_signal", ReadSignal, read, true,
        "A published signal's numbers, the latest publication's or the whole dataset's: a page of them as a table, or with `path` all of them in a file for a program (guide files). A number that cannot be used (not taken yet, not valid, not finite) is null."),
    command!("list_files", ListFiles, read, true,
        "The workspace's files and folders, workspace-relative, a page at a time."),
    command!("read_file", ReadFile, read, true,
        "A workspace file: text a page of bytes at a time, a PNG/JPEG as an image, a Figure archive (.npz) as a summary of its datasets, sections and members."),
    command!(Calls "wait_for", WaitFor, true,
        "Re-read a read command until one field of its reply equals a value: that reply as `result`, or the last one with timed_out."),
    command!(Calls "batch", Batch, false,
        "Make already-decided calls in order (at most 16); stops at the first that is refused or fails, that timed_out, whose wait has not reached what it is for, or that is not as its `expect`; earlier effects stay."),
    command!("close_experiment", CloseExperiment, control, false,
        "Close the experiment as the window's close button does: stop every run, close the devices, end the program."),
    command!("show_window", ShowWindow, control, false,
        "Show a window in front by the name get_state windows lists it under (devices, task-console, figure-viewer-<n>, control:<device>, review:<node>, ...); answers once it is on screen -- a window just made once its page has drawn its first whole state (a control: its device read) -- or with an error if it closes or is hidden first."),
    command!("open_recorded_pulse", OpenRecordedPulse, control, false,
        "Open the pulse a run of the opened Figure played (open {path} opens one) in the Pulse Editor as an unsaved draft."),
    command!("list_signals", ListSignals, read, true,
        "The signals there are to plot, read or wait for: each one's name, shape (repeat × point × cell), unit, whether it has data (published) and whether its run is over (sealed). Name one for its axes and its newest publication."),
    command!("get_fit", GetFit, read, false,
        "The panel's fit, of all the data there is when you ask, as a table: parameter names and units, then per fitted cell its values, standard errors and reduced chi-square, or why its fit failed. A number that is none is null."),
    command!("wait", Wait, read, true,
        "Wait until a node's run has completed (or is ready, or asks the operator), or a signal has newer data: reached; or false at once when that can come no more; or timed_out. \
        Calls sent side by side are answered side by side, in no order: what is to come after the wait goes into one batch with it."),
    command!("stop_all", Empty, control, false,
        "Stop every run and drive every registered output (the pulse board, RF outputs) to its safe state; answered once all of it has. Nothing asked of them before it is done after it. Never refused."),
    command!("add_panel", AddPanel, control, false,
        "Add a plot panel of a live signal (a camera, or a panel-derived signal such as an ROI)."),
    command!("configure", Configure, control, false,
        "Change a panel: what axes play which role (semantic), display parameters, fit model, size, input binding, selectors (ROI/range/threshold/crosshair), viewport or facet focus. Only what is given changes."),
    command!("focus", Focus, control, false, "Open one facet-grid cell full size, or go back to the overview."),
    command!("reset_view", PanelRef, control, false, "Return a panel to automatic limits."),
    command!("fit", PanelRef, control, false, "Run the panel's configured fit now on the data it shows."),
    command!("scope_step", ScopeStep, control, false, "Step a pinned (scoped) axis to a neighbouring coordinate."),
    command!("close_panel", PanelRef, control, false, "Close a panel and release its input."),
    command!("edit_panel", PanelRef, control, false,
        "Open a board panel's Edit: the panel held still on the data it shows now (edit-<panel>), its settings shared with the panel; close it with close_panel."),
    command!("refresh_panel_edit", PanelRef, control, false, "Refresh snapshot: the panel's Edit takes the panel's newest data."),
    command!("open", Open, control, false, "Open a saved Figure archive (.npz) in a new Figure Viewer window, or in the one `window` names."),
    command!("save", Save, control, false, "Save a panel, with all the data there is when you ask, as a PNG, PDF or SVG (by the path's suffix) plus its Figure archive (.npz); the reply lists the files written. \
        Either file already there: nothing is written and the save is refused, naming it, unless overwrite is true."),
    // Workbench: plugins, apparatus and devices.
    command!("list_plugins", ListPlugins, read, true,
        "Installed device and logic-node types and what each is for; with type_id, that one whole: its settings with choices and units, inputs, outputs, device needs, commands. Also the plugins that failed to load."),
    command!("plot_catalog", PlotCatalog, read, true,
        "What panels can do before one exists: plot kinds, facet cell kinds, axis roles, reductions and fit models (formulas and parameters with details)."),
    command!("fit_models", Empty, read, true,
        "The models a series can be fitted with (run.fit): each one's id, label, and parameters with their names and unit relations."),
    command!("get_device_log", DeviceLog, read, true, "The newest log lines of a device instance's plugin."),
    command!("add_device", AddDevice, control, false, "Add a device to the apparatus draft; it opens at apply_devices."),
    command!("remove_device", DeviceRef, control, false, "Remove a device from the apparatus draft; the open instance closes at apply_devices."),
    command!("edit_device", EditDevice, control, false, "Change a draft device's name, type (settings reset) or Init settings."),
    command!("edit_simulation", SimulationValues, control, false, "Change the simulated world's settings in the draft."),
    command!("use_template", UseTemplate, control, false, "Replace the apparatus draft with every virtual (or every hardware) device type."),
    command!("discover_devices", Empty, control, false,
        "Scan for connected hardware; results appear in apparatus.discovered. The ports and instruments the apparatus names are left alone. Every other free serial port is opened and asked, \
        by which a board such as an Arduino may restart, and every other USB or network instrument VISA lists is asked *IDN?: not while another program controls any of them."),
    command!("add_discovered", Discovered, control, false, "Copy a discovered device into the apparatus draft."),
    command!("load_apparatus", OptionalPath, control, false, "Replace the apparatus draft from a zlc.installation file."),
    command!("save_apparatus", SaveApparatus, control, false,
        "Save the apparatus draft as a zlc.installation file; replacing one it did not read in full needs replace_unread."),
    command!("apply_devices", Empty, control, false,
        "Init/Apply: open the devices the draft adds or changes, close those it removes (stopping runs that hold them). Answers when they have, with each one's state, or which did not and why."),
    command!("close_device", DeviceRef, control, false, "Close one open device (its runs stop first); apply_devices reopens it."),
    command!("reconnect_device", DeviceRef, control, false,
        "Connect a disconnected device to its instrument again, once its cable or power is back. apparatus.report says which settings the instrument has not kept; none is set for you."),
    command!("shut_down_devices", Empty, control, false, "Stop every run and close every device. Never refused."),
    command!("restart_serial_port", DevicePort, control, false,
        "Restart the USB device behind a serial port a device on this computer could not open (its unopened_ports, each with the system's words; Windows asks the operator to allow it), then open that device again. It clears a USB-serial adapter that is stuck; a program that has the port open loses it."),
    command!("read_device", ReadDevice, read, false,
        "Read an open device's fields from its instrument: what each reads, in which unit, whether it can be tuned now and why not; units reads fields in another spelling (MHz, mW). Not needed before or after tune_device."),
    command!("tune_device", TuneDevice, control, false,
        "Set one field of an open device, as Device Control's Apply does. The instrument is set and read back within the call: `readback` is what it reads after the change, never an earlier reading. \
        A field a run protects and a value the device does not take are refused with the reason, so nothing has to be checked first."),
    command!("device_query", DeviceQuery, read, false,
        "What an open device can do beside its fields (a stage's home, an SLM's editor): each of its own commands, what it does and takes; or, with `command`, the answer of one that only reads."),
    command!("device_command", DeviceCommand, control, false,
        "Run one of an open device's own commands (a stage's home and stop, an SLM editor's preset and send); answers with what the device answers. device_query {device} lists them."),
    command!("accept_device_risk", DeviceRisk, control, false,
        "Device Control's Accept risk: allow tuning live-safe fields of a device a running node holds."),
    command!("publish_device", PublishDevice, control, false,
        "Remote on hands an open device to another bench computer (its Scan hardware finds it; nothing here uses it meanwhile); off takes it back."),
    command!("share_start", Empty, control, false,
        "Browser sharing on -- the window, read-only, to browsers on the lab network that the operator allows one by one."),
    command!("share_stop", Empty, control, false, "Browser sharing off; every watching browser is told."),
    command!("share_decide", ShareDecide, control, false, "Allow or Reject a browser asking to watch, or Disconnect one."),
    // Workbench: logic nodes and runs.
    command!("add_node", AddNode, control, false, "Add a logic node (measurement, processor or task) as a stopped draft; answers with the issues that keep it from starting."),
    command!("rename_node", RenameNode, control, false, "Rename a logic node; references use its id, so nothing rewires."),
    command!("edit_node", EditNode, control, false,
        "Edit a node's draft: authoring values, source signal, devices, artifact files, auto preview; answers with the issues that keep it from starting."),
    command!("check_node", NodeRef, control, false, "Re-read a node's files and check its draft again: its issues."),
    command!("revert_node", NodeRef, control, false, "Make a running node's draft its running configuration again."),
    command!("estimate_node", NodeRef, read, false, "The node type's estimate of a run with this draft (duration, shots), when it gives one."),
    command!("start_node", StartNode, control, false,
        "Start (or restart) a node: stops the run that holds a device it needs, whoever started that, and starts its own; a processor follows its source. Answers with the run that began, or why none did. Task runs get a run directory."),
    command!("stop_node", NodeRef, control, false, "Stop a node's run; answers when it has ended (what it published is kept, sealed). Never refused."),
    command!("remove_node", NodeRef, control, false, "Remove a node; a running one stops first."),
    command!("answer_request", AnswerRequest, control, false, "Answer the operator request a running node is waiting on."),
    command!("list_runs", ListRuns, read, true, "Runs of this session, a Figure Viewer's nodes' too, newest first, a line each: how it stands or ended, when, and why it failed. It has those going on and the last 50 that ended; get_run tells one whole."),
    command!("get_run", RunRef, read, true, "One run: state, progress, artifacts, and the record of what it was started with and came to (its folder's run.json; start.json until it has ended)."),
    // Workbench: board and layouts.
    command!("order_panels", OrderPanels, control, false, "Reorder the board's panels."),
    command!("rename_panel", RenamePanel, control, false, "Name a panel (null returns to the automatic name)."),
    command!("set_panel_interval", PanelInterval, control, false, "A panel's update interval: 100, 200, 400 or 800 ms."),
    command!("set_panel_overlay", PanelOverlay, control, false,
        "Draw an image panel with a judgement's site rings (Occupancy's occupied, ...): their status colours from the same shot."),
    command!("publish_panel_outputs", PublishOutputs, control, false, "Which ROI/fit outputs a panel publishes as signals."),
    command!("set_board", SetBoard, control, false, "Pause or resume live display; turn plot gestures on or off."),
    command!("save_layout", OptionalPath, control, false, "Save the board (logic drafts and panels) as a zlc.console-board file."),
    command!("load_layout", LoadLayout, control, false,
        "Replace the board from a zlc.console-board file; refused while nodes run unless stop_running. notes say what could not be kept, issues what keeps each node from starting."),
    command!("read_layout", LayoutFile, read, true, "What a layout file would load, without loading it."),
    command!("set_diagnostics", SetDiagnostics, control, false,
        "Set how much memory the data of recent publications is kept within for a diagnostics archive (MiB; 0 keeps none). Every \
         signal is kept for the same length of time, the oldest going first; the state's diagnostics section says how far back it goes."),
    command!("export_diagnostics", ExportDiagnostics, control, false,
        "Write the diagnostics archive (the last hour's journal of commands, runs, board commands, publications, camera frames and \
         drawn reads, with the board's layout, apparatus, state and the pulse and Config files it names; no acquired data) into the \
         workspace's diagnostics folder: {path, segments, files, data_files, bytes}. data: false leaves out the kept data of recent \
         publications (data/, one .npy per signal and run), which is carried otherwise."),
    command!("clear_board", ClearBoard, control, false, "Remove every logic node and panel; refused while nodes run unless stop_running."),
    command!("list_recipes", RecipeName, read, true, "Experiment recipes in the workspace, or one with its parameters and defaults."),
    command!("run_recipe", RunRecipe, control, false,
        "Load a recipe's layout with parameters and start its nodes; answers with the result panels and the run its last node began, or which node did not start and why."),
    // Pulse: the board and its documents (docs/PULSE_V3.md).
    command!("pulse_describe", PulseDocument, read, false,
        "A pulse document's API fields in the order it plays them and its scan slots (field_id, label, kind, unit, value, is_dac, \
         limit_lo, limit_hi, and grid {step, ties}: the values a scan plan's points are put on), API fields with no scan plan \
         (unscannable) and its periods."),
    command!("pulse_run", PulseRun, control, false,
        "Play a pulse document on the attached board with these API values (and a scan table): compile, load, fire. The receipt: \
         command_id for pulse_wait_done, the values played, the table as played, timing (period starts, lane rising edges, ticks)."),
    command!("pulse_wait_done", PulseWait, read, false,
        "Wait until a pulse has played: its report (command_id, elapsed_seconds, cursor), or timed_out while it plays. An error says why it did not play to its end (it failed, or was \
         stopped) or that the board has played another since. Anybody may ask, and again: the board keeps its last one's."),
    command!("pulse_schedule", PulseSchedule, read, false,
        "When one digital lane of the attached board rises in every shot it holds or plays, for whoever that lane triggers: {revision, \
         state none|loaded|playing|stopped|done, command_id (null until the board has answered the FIRE), run_repeats (shots per scan point; 0: the first point without end), scan_repeats \
         (table sweeps; 0: without end), sent_us, answered_us (this computer's clock when the FIRE was sent and answered), lane, \
         points: [{rising: [seconds after the point begins], duration: seconds}]}. Any client may read it, whoever holds the board."),
    command!("pulse_estimate", PulseEstimate, read, false,
        "The Pulse ticks a scan plan schedules, compiled for the attached board with its Config: per API point the board table's \
         ticks, its first row's and the output-delay bound; sums over the points; clock_hz."),
    command!("pulse_stop", Empty, control, false,
        "Drive the pulse board SAFE now: what plays on it stops, and no play asked for before begins after it. While a run holds the \
         board it is refused (device is in use by <node>): stop that node, whose own Stop makes the board safe."),
    command!("pulse_state", Empty, read, false,
        "The Pulse Editor's facts: the open pulse (`authored`: all that pulse_edit writes, in its words, and the outputs), scan table, Config, \
         Subpulse draft, board, and `last_warning`: all that was warned of since the last command, whosever that was."),
    command!("pulse_open", PulseOpen, control, false, "Open a pulse document in the Pulse Editor."),
    command!("pulse_save", PulseSave, control, false, "Save the Pulse Editor's draft as a zlc.pulse document (the file names the pulse)."),
    command!("pulse_new", PulseDiscard, control, false, "Start a new two-period pulse on the attached (or deployed) board."),
    command!("pulse_clear", PulseDiscard, control, false, "Clear the pulse to one safe period, keeping its file path."),
    command!("pulse_edit", PulseEdit, control, false,
        "One edit of the open pulse (durations, TTL levels, DAC steps, delays, bindings, brackets, periods, spacers, ports): what it changed of pulse_state, or why it is refused."),
    command!("pulse_scan", PulseScan, control, false, "The Scan page: write, run or load the scan table; its repeats."),
    command!("pulse_config", PulseConfig, control, false, "The Value Config page: edit, load, save the value file; Config on/off; field names."),
    command!("pulse_subpulse", PulseSubpulse, control, false, "Subpulses: group periods, open/save/insert subpulse files, edit one."),
    command!("pulse_target", PulseTarget, control, false, "Apply the Target page (offline: re-wire; attached: rename outputs)."),
    command!("pulse_preview", PulsePreview, control, false, "The Preview page's timeline: off rows, size, gestures, save as PNG. To look at it: get_panel_image {panel: pulse-preview}."),
    command!("pulse_page", PulsePage, control, false, "Show one page of the Pulse Editor."),
    command!("pulse_connect", PulseConnect, control, false,
        "Attach the Pulse Editor to the virtual board, a remote pulse server, or nothing (refused while the apparatus owns the board)."),
    command!("pulse_validate", Empty, read, false, "Compile what On Pulse would play, with the loaded Config, without touching the board."),
    command!("pulse_fire", Empty, control, false,
        "On Pulse: load what the editor shows and play it (Run and Scan repeats as authored). Answers once it plays, with the command_id for pulse_wait_done, `until_stop` if it repeats without end; or why it does not."),
    command!("pulse_hold", Empty, control, false, "Play the scan point the board is on, held until Stop."),
    command!("pulse_step", PulseStep, control, false, "Hold the scan point delta away from the held one."),
    command!("pulse_sync", PulseDiscard, control, false,
        "Bring the pulse the board holds into the editor (it replaces unsaved changes only with discard_changes)."),
];

pub fn find(name: &str) -> Option<&'static CommandSpec> { COMMANDS.iter().find(|spec| spec.name == name) }

/// What a new client reads first (kept short on purpose; `guide` holds the rest).
pub fn instructions() -> String {
    String::from(
        "ZLC v3 runs a neutral-atom experiment: devices, Pulse timing, camera and waveform acquisition, Calibration, \
         Occupancy, Frame Survival, Derive, Seamless Scan, SLM tasks, live plot/facet/fit panels and saved Figure \
         archives. The window and you send the same commands: what you do shows on screen, the operator's edits show \
         in get_state.\nlist_experiments names the programs running on this computer; every call says which it is for, \
         `experiment`.\nStart with guide (topic overview) and list_plugins. The workspace's \
         EXPERIMENT_CONTEXT.md (read_file), when present, holds this apparatus's settings.\nAddress logic nodes by \
         node_id; name is the operator's label and may change. Signals are @logic/<node_id>/<output>.\nThe native \
         chain already computes occupancy and conditional survival; panels pool repeats, facet by site and fit. \
         Configure panels and fits before Start; read results with get_fit and read_signal, not external scripts. A \
         program that needs a signal's data whole reads the file read_signal {path} writes (guide files).\n\
         A reply is how the command came out: the run that began or why none did, a draft's issues, each device's \
         state; timed_out when it still goes on after 30 s. A run goes on after its Start: wait {node, until}. Never \
         replay an uncertain Start, Fire or Apply: read get_state first. batch {calls: [{tool, arguments}]} makes \
         already-decided calls in order and stops at the first that did not come about. stop_all is never refused.")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_command_has_an_object_schema_and_validates_its_examples() {
        for spec in COMMANDS {
            let schema = spec.tool()["inputSchema"].take();
            assert_eq!((schema["type"].clone(), schema["description"].clone()), (json!("object"), Value::Null), "{}: what it is for stands beside the schema", spec.name);
            assert!(!spec.tool().to_string().contains("  "), "{}: a line's indent is in its words", spec.name);
        }
        let ok = [
            ("add_panel", json!({"signal": "camera/frames", "kind": "image"})),
            ("configure", json!({"panel": "panel-1", "parameters": {"colormap": "viridis"},
                                 "selectors": [{"kind": "area", "value": {"x": [1, 2], "y": [3, 4]}, "facet_index": null}],
                                 "viewport": null, "fit": {"model": "gaussian_offset"}})),
            ("focus", json!({"panel": "panel-3", "index": null})),
            ("wait", json!({"signal": "@logic/camera_measurement/frames", "timeout_seconds": 5})),
            ("stop_all", json!({})),
            ("edit_node", json!({"node": "occupancy", "values": {"model_kind": "default"}, "expected_draft_revision": 3})),
            ("answer_request", json!({"node": "calibration", "request": "calibration#1:1", "response": null})),
            ("wait", json!({"node": "calibration", "until": "completed"})),
            ("get_state", json!({"device": "rf", "sections": ["pulse", "stop_all"]})),
            ("read_signal", json!({"signal": "@logic/occupancy/counts", "dataset": true, "path": "data/counts.npz"})),
            ("device_query", json!({"device": "stage"})),
            ("device_command", json!({"device": "slm", "command": "editor_preset", "arguments": {"kind": "Grid"}})),
        ];
        for (name, params) in ok { find(name).unwrap().validate(&params).unwrap_or_else(|e| panic!("{name}: {e}")); }
        let bad = [
            ("start_node", json!({})),
            ("add_panel", json!({"signal": "camera/frames", "kind": "scatter"})),
            ("configure", json!({"panel": "panel-1", "colour": "red"})),
            ("configure", json!({"panel": "panel-1", "selectors": [{"kind": "lasso", "value": 1, "facet_index": null}]})),
            ("stop_all", json!({"now": true})),
            ("device_command", json!({"device": "stage"})),
            ("device_command", json!({"device": "stage", "command": "home", "speed": 1})),
            ("use_template", json!({"template": "lab"})),
            ("publish_panel_outputs", json!({"panel": "panel-1", "outputs": {"center": "yes"}})),
            // Not a section: list_runs has them.
            ("get_state", json!({"sections": ["runs"]})),
        ];
        for (name, params) in bad { assert!(find(name).unwrap().validate(&params).is_err(), "{name} {params}"); }
        // Every command that waits has one limit, and says it.
        for (name, mut params) in [("wait", json!({"node": "n"})), ("wait_for", json!({"tool": "get_state", "path": [], "equals": 1})), ("pulse_wait_done", json!({"command_id": 1}))] {
            assert_eq!(find(name).unwrap().tool()["inputSchema"]["properties"]["timeout_seconds"],
                       json!({"type": ["number", "null"], "minimum": 0, "maximum": 1800.0, "description": "At most this long, in seconds (default 30, at most 1800)."}));
            for (seconds, taken) in [(json!(0), true), (json!(1800), true), (Value::Null, true), (json!(1800.5), false), (json!(-1), false), (json!(1e300), false)] {
                params["timeout_seconds"] = seconds.clone();
                assert_eq!(find(name).unwrap().validate(&params).is_ok(), taken, "{name} {seconds}");
            }
        }
    }

    /// A client that makes its model's words of a schema drops what names no type, with its description, and takes
    /// "anything" for a text (Codex does both); what stands beside a `$ref`, a reader of older schemas drops. And every
    /// argument is explained.
    fn typed(at: &str, schema: &Value) {
        assert!(["type", "$ref", "anyOf"].iter().any(|word| !schema[word].is_null()) && schema["prefixItems"].is_null(), "{at} does not say what it is: {schema}");
        assert!(schema["$ref"].is_null() || schema["description"].is_null(), "{at} is explained beside a $ref");
        let named = ["properties", "$defs"].iter().flat_map(|group| schema[group].as_object().into_iter().flatten());
        for (name, inner) in named { typed(&format!("{at}.{name}"), inner); }
        for (name, inner) in schema["properties"].as_object().into_iter().flatten() { assert!(!inner["description"].is_null(), "{at}.{name} is not explained"); }
        for inner in schema["anyOf"].as_array().into_iter().flatten().chain(Some(&schema["additionalProperties"]).filter(|others| others.is_object())) { typed(at, inner); }
        if schema["type"] == "array" || schema["type"].as_array().is_some_and(|kinds| kinds.contains(&json!("array"))) { typed(&format!("{at}[]"), &schema["items"]); }
    }

    /// Codex leaves out the descriptions of a schema longer than 5000 bytes.
    #[test]
    fn every_argument_says_what_it_is() {
        for spec in COMMANDS {
            let schema = &spec.tool()["inputSchema"];
            typed(spec.name, schema);
            assert!(schema.to_string().len() < 5000, "{} takes {} bytes to say", spec.name, schema.to_string().len());
        }
        let ok = [
            ("pulse_run", json!({"document": "pulses/mot.json", "api_values": {"hold": [12.5, "us"]}})),
            ("pulse_edit", json!({"edit": "period_add", "before_item": null})),
            ("pulse_edit", json!({"edit": "reorder", "order": [["period", "period1"], ["bracket", "bracket1:start"]]})),
            ("pulse_edit", json!({"edit": "duration", "period_id": "period1", "value": "1.50", "unit": "ms"})),
            ("pulse_config", json!({"op": "edit", "rows": [["cooling", 1.5, "V"], ["probe", "", "V"]]})),
            ("tune_device", json!({"device": "rf", "field": "power", "value": -10, "unit": "dBm"})),
        ];
        for (name, params) in ok { find(name).unwrap().validate(&params).unwrap_or_else(|e| panic!("{name}: {e}")); }
        assert!(find("pulse_run").unwrap().validate(&json!({"document": "mot.json", "api_values": {"hold": ["us", 12.5]}})).is_err());
    }

    #[test]
    fn the_capability_map_stays_short() {
        let text = instructions();
        assert!(text.len() < 2048, "{} bytes", text.len());
    }
}
