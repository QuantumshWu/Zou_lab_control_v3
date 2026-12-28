// The workbench sections of the accepted state (docs/WORKBENCH_COMMANDS.md
// §3 on claude/v3-workbench).  The views render these and send §4's commands;
// none of the rules behind them lives in the UI.
// A row says at its own level what its thing is and does; what only its window
// needs, to draw its form, is under its `form`.
import type { Control } from "./protocol.js";
import type { FieldSpec, TreeGroup, Value } from "./fluent/index.js";

/** A workbench form field: the panel Control shape plus §3.7's additions. */
export type WorkbenchControl = FieldSpec & Partial<Pick<Control, "section">> & {
  required?: boolean;
  enabled?: boolean;
  problem?: string;
  blank_label?: string;
  /** The form section the field stands in (AuthoringField.group); the Edit page titles each change. */
  group?: string;
  /** Its switch is off: the row is not drawn (its value stays in the draft). */
  hidden?: boolean;
};

export type Workspace = {
  root: string; data: string; today: string; pulses: string;
  layout: { path: string; dirty: boolean } | null;
  notes: string[];
};

export type DeviceType = {
  type_id: string; family: string; label: string; description?: string;
  /** How the family reads as a card title. */
  family_label: string;
  /** The type can scan for its hardware (Scan hardware). */
  discoverable?: boolean;
  capabilities: string[]; physical_outputs: { name: string }[]; addable: boolean;
};

export type Apparatus = {
  path: string; dirty: boolean;
  /** Why the file at `path` was not read in full (v2 `_path_unread`): Save goes through Save as. */
  unread?: string | null;
  simulation?: Record<string, Value>;
  unavailable: { module: string; reason: string }[];
  templates: string[];
  /** The last scan's finds; `note`: the scan's one line on the hardware found (never part of the row Add puts in the draft). */
  discovered: { instance_id: string; type_id: string; role: string; parameters?: Record<string, unknown>; note?: string }[];
  action: "init" | "apply" | "shut_down" | null;
  busy: string | null;
  /** The device types are still being found: Add, a template, Scan and Init wait; Open and Save do not. */
  discovering?: boolean;
  /** The Device Manager's last line (v2 _report): text and its status word. */
  report?: { text: string; severity: "idle" | "task" | "warning" | "error" };
};

/** A device's field as Device Control draws it: what its row says and the row's form, as one. */
export type TunableField = WorkbenchControl & {
  current: Value;
  desired: Value;
  live_write: boolean;
  device_limits: [number, number] | null;
  /** The reading and the device's own range in words (v2 format_quantity, in the row's spelling;
   * an inexact conversion rounded after "≈ "), and with every digit (their tooltips). */
  current_text: string;
  limits_text: string;
  current_exact?: string;
  limits_exact?: string;
  editable: boolean;
  reason?: string;
  /** Said under an editable row: it is editable only at the risk accepted while a run holds the device. */
  note?: string;
  /** The row at rest: Ready, Protected, Stands outside its bounds. */
  status: string;
  severity: "idle" | "warning";
  /** Read in the unit the apparatus keeps for it (the operator's pick, saved with the apparatus). */
  unit_kept?: boolean;
};

/** What a device's field is, reads and allows; how it is drawn and entered is its form. */
type FieldFacts = "name" | "label" | "current" | "unit" | "editable" | "reason";
export type FieldRow = Pick<TunableField, FieldFacts> & { form: Omit<TunableField, FieldFacts> };

export type DeviceRow = {
  instance_id: string; role: string; type_id: string; family: string;
  parameters?: Record<string, unknown>;
  /** `disconnected`: open, its instrument not answering (`error`: why) until the operator's Reconnect or Close. */
  state: "draft" | "opening" | "open" | "disconnected" | "closing" | "failed";
  close_failed?: boolean;
  /** The operator's Reconnect of a disconnected one is under way (reconnect_device). */
  reconnecting?: boolean;
  /** Serial ports its open or search could not open, each with the system's words: any can have its USB device restarted (restart_serial_port). */
  unopened_ports?: { port: string; error: string }[];
  pending: "add" | "change" | "remove" | null;
  error: string | null;
  claimed_by: { node_id: string; run: string; protected_fields: string[] }[];
  physical_outputs: { name: string }[];
  commands: string[];
  fields: FieldRow[] | null;
  /** Operator accepted the risk of tuning this claimed device (accept_device_risk). */
  risk_accepted?: boolean;
  /** Remote on: handed to another bench computer (publish_device). */
  published?: boolean;
  /** An open device of this computer, which Remote may hand over. */
  publishable?: boolean;
  /** A device another bench computer publishes: where it is and what it is there. */
  remote?: { host: string; port: number; instance_id: string; publisher: string; role: string; type_id: string; label: string } | null;
  /** Who holds this computer's pulse board while another client of its pulse server does ("192.168.50.1 (bench peer)"); null while it is this application's. */
  held_by?: string | null;
  form: {
    /** Its construction parameters. */
    controls: WorkbenchControl[];
    /** The window its Control opens instead of the field form (`slm-editor`), or "". */
    control_window?: string;
    /** Device Control's title and policy line, once the device was read. */
    policy: { owners: string[]; reason: string; risk_enabled: boolean } | null;
  };
};

/** AI clients (the `clients` section): whether they may operate or only look, what one last changed, and the zlc-mcp that
 * LabTwin's robots have, whether it is this ZLC's, or why LabTwin's list cannot be read (null: no LabTwin here). */
export type Clients = {
  operate: boolean; last: { client: string; command: string; of: string | null; at: string } | null;
  labtwin: { registered: string | null; own: boolean; error: string | null } | null;
};

/** Browser sharing (the `share` section): where browsers watch, and who asks or watches. */
export type Share = {
  active: boolean; urls: string[]; port: number | null; error: string | null;
  clients: { id: string; address: string; browser: string; status: "pending" | "connected" }[];
};

export type RunRow = {
  run: string; node_id: string;
  state: "starting" | "running" | "stopping" | "completed" | "stopped" | "failed";
  ready: boolean; started_at: string; ended_at: string | null;
  progress: { message: string; current: number; total: number } | null;
  request: { request: string; kind: string; title: string; message: string; payload: Record<string, unknown> } | null;
  directory: string | null;
  artifacts: { name: string; path: string; role: string; contract_id: string; size_bytes: number }[];
  generation: string | null; stop_reason: string | null; error: string | null;
};

export type LogicRow = {
  node_id: string; name: string; type_id: string;
  node_kind: "measurement" | "processor" | "task" | "panel_publisher" | string;
  draft_revision: number;
  values: Record<string, Value>;
  source_signal: string | null;
  device_keys: Record<string, string>;
  /** Each file input as the draft holds it: a path, or the files with the frames each claims. */
  artifact_inputs: Record<string, ArtifactValue>;
  auto_preview: boolean;
  outputs: { signal: string; contract: string; label: string; shape: string | null }[];
  issues: string[];
  can_start: boolean;
  /** Anything to stop: running, following its source, a queued start. */
  can_stop: boolean;
  edited: boolean;
  state: "idle" | "draft" | "running" | "warning" | "error";
  status: string;
  phase: "idle" | "following" | "waiting" | "starting" | "running" | "stopping" | "removing";
  run: RunRow | null;
  form: {
    description?: string;
    controls: WorkbenchControl[];
    /** The draft fields a selector of its output writes (v2 SelectionMapping.draft_fields). */
    selector_fields?: string[];
    /** The source row's words (the input's name, "Signal bundle"); null where the draft uses no dataset input. */
    source_label: string | null;
    source_choices: [string, string][];
    /** Its Signal picker's tree (v2 _source_choices); absent for a bundle, offered flat. */
    source_tree?: TreeGroup[] | null;
    /** The field that turns the dataset input on, if one does; its row stands under that field. */
    source_gate?: string | null;
    device_choices: Record<string, [string, string][]>;
    /** How each device argument reads as a row label. */
    device_labels: Record<string, string>;
    /** A device a field turns on, by argument: that field's name; its row stands under the field. */
    device_gates?: Record<string, string>;
    /** The node's file inputs as it declares them (label, its codec's dialog filter, frame claims). */
    artifact_specs?: { name: string; label: string; file_filter: string; required: boolean; frame_claims: boolean }[];
    /** The node declares a preview the Plot switch would open. */
    preview_offered: boolean;
    /** The node editor's model its plugin answers (the latest one while a newer draft is being
     * asked): the editor of that kind draws it in place of the fields it manages.
     * `editor_facts_error`: why it could not. */
    editor_facts?: EditorFacts | null;
    editor_facts_error?: string | null;
    /** `editor_facts` answers an older draft; the current one's answer is on its way. */
    editor_facts_pending?: boolean;
  };
};

export type ArtifactValue = string | null | { path: string; frames?: string[] }[];

export type EditorFacts = { editor: string; manages: string[] } & Record<string, unknown>;

export type NodeType = { type_id: string; label: string; node_kind: string; publishes: string; description?: string };

export type Board = {
  panels: { panel: string; title: string | null; name: string; interval_ms: number; published_outputs: Record<string, boolean>;
    /** The judgement whose site rings the image is drawn with ("": none). */
    overlay_signal: string;
    /** Setting's Signal and Overlay pickers (v2 keyed_choice): the trees they open, the Overlay's the
     * judgements of the panel's measurement (a Figure's panel has none). `outputs`: what the panel can
     * publish (v2 publisher fields); `live`: its signal exists now. */
    form: { signal_tree: TreeGroup[]; overlay_tree?: TreeGroup[];
      outputs: { name: string; label: string; signal: string; shape: string | null; live: boolean; published: boolean }[] } }[];
  paused: boolean;
  selectors: boolean;
  /** The Task Console's last line (v2 ConsolePresenter._report). */
  report?: { text: string; severity: "idle" | "task" | "warning" | "error" };
  active_task: string | null;
  frozen: Record<string, string>;
};
