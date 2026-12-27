// "<role> Addressing Editor" (an addressing card's Control): the header chooses
// the output (AWG0, AWG1) and says how the card stands (its Board popup: the
// card, its clock, its tone mode, its temperature, what is still to confirm on
// hardware); the Program page is the output's program -- periods one after
// another (each a set of gates that start together: tones, shape, scale, phase;
// a period without gates a wait of its own length) and one level of repeat
// blocks of periods, its timing and what it compiles to (duration, segments,
// resolution, peak amplitude sum, issues), and every tone's lane on one time axis
// with the gates drawn as their shapes; the Tones page is the tone table; the Shapes
// page the shape library.  The strip under them says the editor's status, with
// Revert, All off, Trigger once, Trigger both and Write to card.  The configuration, its
// compilation, its rules and the card are the device's (its editor_* commands,
// its `addressing_editor` notice); this page draws what the notice states and
// sends what the operator does -- it compiles and checks nothing.
import {
  CheckCombo, ComboBox, GroupBox, LaneView, Menu, PathEdit, Splitter, TableView, Popup, Readout, readoutText, Segmented, StatusStrip, TabWidget, command, element, form, frame,
  confirm, prompt, row, ruledList, setElided, setState, setText, setTitle, spinBox, statusDot, summary, timeText,
  type Lane, type SpinBox, type StatusWord, type Value, type Command as Button,
} from "../fluent/index.js";
import type { State } from "../protocol.js";
import { queueStatus, type View, type ViewContext } from "../shell.js";
import type { DeviceRow } from "../workbench.js";

// ------------------------------------------------------------------ the contract (SPEC §1.2, §4.0)
/** One tone: its frequency (whole Hz), its idle (the amplitude code it holds outside its gates: before the trigger,
 * between gates, after the last; 0 keeps it dark, non-zero keeps it on), its initial phase code, its label ("" for none), and what an import could not
 * take of it (`note`). */
type IdleMode = "off" | "on" | "custom";
type Tone = { index: number; frequency_hz: number; idle: number; idle_mode: IdleMode; idle_custom: number; phase: number; label: string; note: string | null };
/** A shape of the card's library (both outputs share it): its normalized amplitude points, its phase codes or none,
 * each point's length (`sample_ns`, shown as "Length per point"), its whole length, and the gates that use it (as the
 * device names them). */
type Shape = { name: string; samples_amplitude: number[]; samples_phase: number[] | null; sample_ns: number; duration_ns: number; source: string; used_by: string[] };
/** A gate: a shape played on some tones at a scale and a phase, from its period's start (SPEC §4.2, the period model). */
type Gate = { tones: number[]; shape: string; scale: number; phase: number };
/** A period: gates that start together, as long as its longest shape; without gates, a wait of `duration_ns`. */
type Period = { gates: Gate[]; duration_ns?: number };
/** A repeat block: periods played `repeat` times (one level). */
type Block = { repeat: number; items: Period[] };
type Item = Period | Block;
/** One gate where it landed on one tone, for the lanes: its period ([row] or [row, period in its block]) and its gate. */
type Span = { start_ns: number; end_ns: number; shape: string; scale: number; phase: number; period_path: number[]; gate: number };
/** The compiler's lengths, row for row with the program (SPEC §4.2 awgs[].durations): a period's (a wait's own) and each
 * of its gates', a block's and each of its periods'; null where the draft does not settle one. */
type PeriodLength = { duration_ns: number | null; gates: (number | null)[] };
type BlockLength = { duration_ns: number | null; items: PeriodLength[] };
type Compiled = { ok: boolean; issues: string[]; duration_ns: number; segments_used: number; segments_limit: number; peak_sum: number; peak_segment: number | null };
type Output = {
  awg: number; label: string; trigger_input: string; idle_on: number; tones: Tone[]; program: Item[]; durations: (PeriodLength | BlockLength)[]; compiled: Compiled;
  lanes: { tone: number; spans: Span[] }[]; amplitude_limit: number; armed: boolean;
  /** Started here (Trigger once / Trigger both): it plays its gates once (the card has no looping). */
  started: boolean; safe: boolean;
};
/** The card: its PCI location (which card it is), this open's id ("0x130000") and bus, its clock, its tone mode, its
 * temperature (null: no reading, as a card answering 0 K gives). */
type Board = { location: string; card_id: string; bus: number; opened: boolean; clock_mode: string; clock_mhz: number; temperature_c: number | null };
type EditorState = {
  open: boolean; status: string; status_word: StatusWord; error: string | null; dirty: boolean; safe: boolean; write_enabled: boolean;
  scan_awg?: number | null;
  board: Board; awgs: Output[]; shapes: Shape[]; limits: { channels: number }; hardware_checks: string[];
  /** The card's one segment length, both outputs' (0: no sequence), and what set it. */
  grid_ns: number; grid_set_by: string;
};
/** A file the editor reads or writes: its dialog's caption, its filter, its name. */
type FileSpec = { name: string; filter: string; title: string };
/** What the editor offers besides its state (its first notice carries it): one segment tick in ns, its files. */
type Catalog = { tick_ns: number; files: Record<"import_csv" | "export_csv" | "import_shape" | "save_config" | "open_config", FileSpec> };
/** The `addressing_editor` notice as its page is given it (windows.rs): its device and the notice's value. */
type Notice = { device: string; notice: { state: EditorState; catalog?: Catalog } };

const isBlock = (item: Item): item is Block => "repeat" in item;
const clone = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;

/** The units a column of numbers is read in: what one of each is in its base unit. A displayed number converts; a typed one keeps its digits. */
const FREQUENCY_UNITS: readonly [string, number][] = [["Hz", 1], ["kHz", 1e3], ["MHz", 1e6]];
const TIME_UNITS: readonly [string, number][] = [["ns", 1], ["µs", 1e3], ["ms", 1e6]];
const scaleOf = (units: readonly [string, number][], unit: string): number => units.find(([name]) => name === unit)?.[1] ?? 1;
/** The widest each kind of column shows, so its width never follows what it holds: a 16-bit code, a frequency in
 * the finest unit's digits, a time in the picked unit, a time read in the unit that suits it (timeText). */
const CODE_SAMPLE = "-32768";
const FREQUENCY_SAMPLE = "0000000000.000";
const TIME_SAMPLE = "-00000000.000";
const TIME_TEXT_SAMPLE = "000.000 ms";
/** A whole number of base units in `scale`, every digit it has. */
const inUnit = (value: number, scale: number): string => String(Number((value / scale).toFixed(Math.max(0, Math.round(Math.log10(scale))))));
const code = (value: number): string => String(Math.round(value));
const toneName = (tone: Tone): string => tone.label ? `${tone.index} · ${tone.label}` : String(tone.index);

/** A number box that commits what is typed on Enter or on leaving it, and a step at once; the owner's value is
 * written into it only while it is not being typed into. */
class NumberBox {
  readonly spin: SpinBox;
  constructor(label: string, private integer: boolean, bounds: () => [number | null, number | null], step: () => number, commit: (value: number) => void = () => {}) {
    this.spin = spinBox({ step, bounds, decimal: !integer, label, commit });
    const input = this.spin.input;
    input.addEventListener("change", () => { const value = this.value; if (value !== null) commit(value); });
    input.addEventListener("keydown", event => { if (event.key === "Enter") input.blur(); });
  }
  get value(): number | null {
    const text = this.spin.text.trim();
    const value = text === "" ? NaN : Number(text);
    return Number.isFinite(value) ? (this.integer ? Math.round(value) : value) : null;
  }
  show(value: number): void {
    if (document.activeElement === this.spin.input) return;
    const text = String(value);
    if (this.spin.text !== text) { this.spin.input.value = text; this.spin.refresh(); }
  }
  set disabled(disabled: boolean) { if (this.spin.input.disabled !== disabled) { this.spin.input.disabled = disabled; this.spin.refresh(); } }
}

// ------------------------------------------------------------------ the program's rows
/** One row of the program table: a block, a period (at the top or in a block: its `path`) or a gate of a period. */
type Entry =
  | { kind: "block"; key: string; path: [number]; item: Block }
  | { kind: "period"; key: string; path: number[]; item: Period }
  | { kind: "gate"; key: string; path: number[]; gate: number; item: Gate };
const pathKey = (path: readonly number[]): string => path.join(".");
const gateKey = (path: readonly number[], gate: number): string => `${pathKey(path)}:${gate}`;
/** A row's number as the device's issues say it: "row 3", "row 3, period 1", "gate 2". */
const pathWords = (path: readonly number[]): string => path.map(at => at + 1).join(".");
const isWait = (period: Period): boolean => !period.gates.length;
/** A gate with nothing chosen yet (Add period, Add gate): the library's first shape. */
const newGate = (shape: string): Gate => ({ tones: [], shape, scale: 0, phase: 0 });

// ------------------------------------------------------------------ the window
class AddressingEditorWindow implements View {
  readonly key = "addressing-editor";
  readonly title = "Addressing Editor";
  readonly windowTitle: string;
  readonly root = element("div", "window addressing-editor");
  private state: EditorState | null = null;
  private catalog: Catalog | null = null;
  private named = "";
  /** A refusal of this window's own command, the newest word until the editor speaks again (as the SLM Editor's). */
  private refusal = "";
  private awg = 0;
  private frequencyUnit = "MHz";
  private timeUnitName = "µs";
  /** The picked row of the program (a block, a period or a gate, by its key). */
  private gate: string | null = null;
  private tone: string | null = null;
  private shape: string | null = null;
  private collapsed = new Set<string>();
  // header
  private dot = statusDot();
  private outputs = new Segmented(value => this.chooseOutput(Number(value)));
  private headline = summary();
  private boardButton: Button = command("Card", () => this.boardPopup.toggle(), { reserve: ["Card 0x000000 · -000.0 °C"], title: "The card: its bus, clock, tone mode, temperature and what is to confirm on hardware" });
  private boardPopup: Popup;
  /** The whole configuration -- both outputs and the shape library -- to a file and back (SPEC §4.2 save_config,
   * open_config): the window's file commands, as the SLM Editor's Load / Save target stand on its page. */
  private openConfig: Button = command("Open configuration…", () => void this.configFile(false),
    { title: "Make a configuration file the draft (both outputs and the shape library); nothing is written to the card until Write to card" });
  private saveConfig: Button = command("Save configuration…", () => void this.configFile(true),
    { title: "Save the draft (both outputs and the shape library) as a configuration file" });
  /** The configuration file last opened or saved here: where the next dialog opens. */
  private configPath = "";
  private boardValues = new Map<string, Readout>();
  /** The card's location in full (it names the card): wrapping, a line break offered after each `#` of the path. */
  private locationText = readoutText();
  private checks = ruledList("addr-checks");
  private checksTitle = element("div", "section-title");
  private tabs = new TabWidget();
  // Program
  private program: TableView<Entry>;
  private addPeriod: Button = command("Add period", () => this.addPeriodAfter(false), { title: "A period after the picked one: gates that start together (one to begin with)" });
  private addWait: Button = command("Add wait", () => this.addPeriodAfter(true), { title: "A period with no gates after the picked one: every tone at its idle for the length typed in its Duration" });
  private addGate: Button = command("Add gate", () => this.addGateTo(), { title: "Add a gate to the picked period (after the picked gate): a shape on some tones, from the period's start. A wait picked becomes a period, as long as its longest gate" });
  private group: Button = command("Repeat", () => this.groupOrUngroup(), { words: ["Repeat", "Ungroup"] });
  private up: Button = command("Move up", () => this.move(-1));
  private down: Button = command("Move down", () => this.move(1));
  private duplicate: Button = command("Duplicate", () => this.copy());
  private remove: Button = command("Remove", () => this.removeEntry(), { role: "destructive" });
  private timeUnits = new ComboBox(value => { this.timeUnitName = String(value); this.show(); });
  /** The vendor's CSV table in and out, in one menu (as the Devices window's New… lists its templates). */
  private fileButton: Button = command("File…", () => this.fileMenu(), { title: "The vendor software's CSV table: import one into this output, or export this output for it" });
  private csvPopup: Popup;
  private csvPath = new PathEdit(() => {}, () => void this.browse(this.csvPath, "import_csv"));
  private csvSegment: NumberBox;
  private facts = new Map<string, Readout>();
  private peakLabel = element("span", "row-label", "Peak sum");
  private issues = element("div", "addr-issues");
  private lanes = new LaneView();
  /** The program table and its lanes (the share kept while the window lives: a page shown again keeps it). */
  private programSplit: Splitter;
  // Tones
  private toneTable: TableView<Tone>;
  private frequencyUnits = new ComboBox(value => { this.frequencyUnit = String(value); this.show(); });
  private addTone: Button = command("Add tone", () => this.newTone());
  private removeTone: Button = command("Remove selected", () => void this.removeTones(), { role: "destructive" });
  private tonesOn: Button = command("Set On", () => this.switchTones("on"), { title: "Use this output's On amplitude for the selected tones outside gates" });
  private tonesOff: Button = command("Set Off", () => this.switchTones("off"), { title: "Set the selected tones' amplitude outside gates to zero" });
  private idleOn = new NumberBox("On amplitude", true, () => [0, this.output()?.amplitude_limit ?? null], () => 1,
    idle_on => { if (idle_on !== this.output()?.idle_on) this.send("set_tones", { awg: this.awg, idle_on, tones: [] }); });
  private fillButton: Button = command("Fill frequencies…", () => this.fillPopup.toggle(), { title: "Give a run of tones frequencies a spacing apart" });
  private fillPopup: Popup;
  private fillLabels: HTMLElement[] = [];
  private fillStart: NumberBox;
  private fillSpacing: NumberBox;
  private fillFirst: NumberBox;
  private fillCount: NumberBox;
  // Shapes
  private shapeTable: TableView<Shape>;
  private importShapeButton: Button = command("Import shape…", () => this.openAtSegment(this.shapePopup, this.shapeSample), { title: "Read a shape from a text file: one point a line, its amplitude (0 to 1) and optionally its phase code" });
  private renameShape: Button = command("Rename…", () => void this.rename());
  // A shape gates play can be removed too: they stay in the draft, the compiler lists them (SPEC §4.2 remove_shape).
  private removeShape: Button = command("Remove", () => { if (this.shape !== null) this.send("remove_shape", { name: this.shape }, "Removing the shape…"); }, { role: "destructive" });
  private shapePopup: Popup;
  private shapePath = new PathEdit(() => {}, () => void this.browse(this.shapePath, "import_shape"));
  private shapeSample: NumberBox;
  private shapeName = element("input");
  private shapeView = new LaneView({ fill: true });
  private shapeBox = new GroupBox("Shape");
  private shapeSummary = summary();
  private shapesSplit: Splitter;
  // the strip
  private strip = new StatusStrip();
  private revert: Button = command("Revert", () => this.send("revert", {}, "Reverting to the saved configuration…"),
    { title: "Put the draft back to the configuration last written to the card" });
  private safe: Button = command("All off", () => this.send("safe", {}, "Switching every tone off…"),
    { role: "destructive", title: "Set every tone's amplitude of both outputs to zero and stop their sequences; Write to card brings them back" });
  private trigger: Button = command("Trigger once", () => this.send("trigger_once", { awg: this.awg }, "Triggering once…"));
  private triggerBoth: Button = command("Trigger both", () => this.send("trigger_both", {}, "Starting both outputs…"));
  private write: Button = command("Write to card", () => this.send("write", {}, "Writing to the card…"), { role: "primary" });

  constructor(private ctx: ViewContext, private device: string) {
    this.windowTitle = `${device} Addressing Editor`;
    // Header: the output chosen, where it stands, the card.
    const header = element("header", "card header");
    const identity = element("div", "identity");
    identity.append(this.dot, element("span", "name", "Output"));
    header.append(identity, this.outputs.root, this.headline, this.openConfig.root, this.saveConfig.root, this.boardButton.root);
    this.boardPopup = new Popup(this.boardButton, this.boardForm(), ["--addr-board-min-w", "--addr-board-min-h"]);
    // Program
    this.program = new TableView<Entry>([
      { key: "step", title: "#", text: entry => this.stepWords(entry), fit: "00.00 · Period", grow: 1 },
      { key: "repeat", title: "Repeat ×", fit: "0000", editable: entry => entry.kind === "block", text: entry => entry.kind === "block" ? String(entry.item.repeat) : "",
        commit: (entry, text) => { const value = this.number(text, true); if (value !== null && entry.kind === "block") this.editBlock(entry.path[0], block => { block.repeat = value; }); } },
      { key: "tones", title: "Tones", left: true, control: (entry, cell, fresh) => this.tonesCell(entry, cell, fresh), width: "var(--signal-combo-w)", grow: 2 },
      { key: "shape", title: "Shape", left: true, control: (entry, cell, fresh) => this.shapeCell(entry, cell, fresh), width: "var(--kind-combo-w)", grow: 1 },
      { key: "scale", fit: CODE_SAMPLE, editable: entry => entry.kind === "gate", title: "Scale (code)", text: entry => entry.kind === "gate" ? code(entry.item.scale) : "",
        commit: (entry, text) => this.editGate(entry, gate => { gate.scale = this.number(text, true) ?? gate.scale; }) },
      { key: "phase", fit: CODE_SAMPLE, editable: entry => entry.kind === "gate", title: "Phase (code)", text: entry => entry.kind === "gate" ? code(entry.item.phase) : "",
        commit: (entry, text) => this.editGate(entry, gate => { gate.phase = this.number(text, true) ?? gate.phase; }) },
      // A wait's length is typed; every row shows its length as the compiler gives it ("—" where the draft leaves it open).
      { key: "duration", fit: TIME_SAMPLE, title: "Duration (µs)", editable: entry => entry.kind === "period" && isWait(entry.item),
        text: entry => { const ns = this.lengthOf(entry); return ns === null ? "—" : inUnit(ns, this.timeScale()); },
        draft: entry => entry.kind === "period" && entry.item.duration_ns ? inUnit(entry.item.duration_ns, this.timeScale()) : "",
        commit: (entry, text) => { const value = this.number(text, false); if (value !== null && entry.kind === "period") this.editPeriod(entry.path, period => { period.duration_ns = Math.round(value * this.timeScale()); }); } },
    ], entry => entry.key, entry => ({ block: entry.kind === "block", period: entry.kind === "period", gate: entry.kind === "gate", wait: entry.kind === "period" && isWait(entry.item) }),
    { column: "step", deepest: 2, depth: entry => entry.kind === "gate" ? entry.path.length : entry.path.length - 1,
      open: entry => entry.kind === "gate" || (entry.kind === "period" && isWait(entry.item)) ? null : !this.collapsed.has(entry.key),
      toggle: key => { if (this.collapsed.has(key)) this.collapsed.delete(key); else this.collapsed.add(key); this.show(); } });
    this.program.chosen = key => { this.gate = key; this.lanes.reveal(key); this.show(); };
    this.program.root.classList.add("addr-program");
    const programPage = element("div", "addr-page");
    const edits = element("div", "addr-toolbar");
    this.timeUnits.root.classList.add("unit-picker");
    this.timeUnits.setChoices(TIME_UNITS.map(([unit]) => [unit, unit] as [Value, string]));
    this.timeUnits.value = this.timeUnitName;
    edits.append(this.addPeriod.root, this.addWait.root, this.addGate.root, this.group.root, this.up.root, this.down.root, this.duplicate.root, this.remove.root, element("span", "spacer"),
      element("span", "row-label", "Time in"), this.timeUnits.root, this.fileButton.root);
    this.csvSegment = new NumberBox("Segment length (ns)", true, () => [1, null], () => this.tickNs());
    const csv = form("addr-popup-form");
    const csvActions = element("div", "form-actions");
    csvActions.append(command("Import", () => {
      const [path, segment_ns] = [this.csvPath.value.trim(), this.csvSegment.value];
      if (!path || segment_ns === null) return;
      this.csvPopup.close();
      this.send("import_csv", { awg: this.awg, path, segment_ns }, "Importing the vendor table…");
    }, { role: "primary" }).root);
    csv.append(row("File", this.csvPath.root), row("Segment length (ns)", this.csvSegment.spin.root), csvActions);
    this.csvPopup = new Popup(this.fileButton, csv, ["--addr-popup-min-w", "--addr-popup-min-h"]);
    // What the program compiles to; its resolution is derived from the program (no setting).
    const timing = element("div", "addr-toolbar addr-summary");
    // Each number as wide as the widest it can say, so none moves the next; the resolution (and what set it, words
    // of any length) closes the row and takes what is left, its words cut there and whole in its tooltip.
    for (const [key, words, samples] of [["duration", "Duration", ["000.000 ms", "000.000 µs", "000.000 ns"]], ["segments", "Segments", ["0000 / 0000"]],
                                         ["peak", "", ["00000 / 00000, before the trigger", "00000 / 00000, segment 0000"]], ["resolution", "Resolution", []]] as const) {
      const value = new Readout("", true).reserve(samples);
      if (key === "resolution") value.root.classList.add("addr-rest");
      this.facts.set(key, value);
      timing.append(key === "peak" ? this.peakLabel : element("span", "row-label", words), value.root);
    }
    const lanesCard = frame(true, "addr-lanes-card");
    lanesCard.append(this.lanes.root);
    // A gate picked on the lanes: its row shown (its period and block unfolded) and picked.
    this.lanes.picked = key => { const [path = ""] = key.split(":"); this.collapsed.delete(path); this.collapsed.delete(path.split(".")[0]!); this.gate = key; this.show(); this.program.pick(key); };
    // The table above, what it compiles to and the lanes below, the operator's splitter between them (the table two
    // thirds of the room by default: the program is what is edited here).
    this.programSplit = new Splitter([this.program.root], [timing, this.issues, lanesCard],
      { share: "--addr-program-share", least: ["--addr-program-least", "--addr-lanes-least"], title: "Drag to share the room between the program and its lanes; double-click for the usual share" });
    programPage.append(edits, this.programSplit.root);
    // Tones
    this.toneTable = new TableView<Tone>([
      { key: "index", title: "Tone", text: tone => String(tone.index), fit: "000",
        tip: tone => [tone.note, "Drag across rows to select tones, Shift-click to extend, Ctrl-click to toggle."].filter(Boolean).join("\n") },
      { key: "label", title: "Label", left: true, width: "calc(18ch + 2 * var(--table-cell-pad))", text: tone => tone.label,
        tip: tone => tone.label, commit: (tone, text) => this.setTone(tone, { label: text }) },
      { key: "frequency", title: "Frequency (MHz)", fit: FREQUENCY_SAMPLE, text: tone => inUnit(tone.frequency_hz, this.frequencyScale()), commit: (tone, text) => {
        const value = this.number(text, false);
        if (value !== null) this.setTone(tone, { frequency_hz: Math.round(value * this.frequencyScale()) });
      } },
      { key: "mode", title: "Outside gates", control: (tone, cell, fresh) => this.idleModeCell(tone, cell, fresh),
        width: "calc(12ch + 6 * (var(--segment-pad) + var(--q)) + 2 * (var(--segment-rim) + var(--table-cell-pad)))" },
      { key: "idle", title: "Amplitude (code)", fit: CODE_SAMPLE, text: tone => code(tone.idle), editable: tone => tone.idle_mode === "custom",
        commit: (tone, text) => { const value = this.number(text, true); if (value !== null) this.setTone(tone, { idle_custom: value }); } },
      { key: "phase", title: "Initial phase (code)", fit: CODE_SAMPLE, text: tone => code(tone.phase),
        commit: (tone, text) => { const value = this.number(text, true); if (value !== null) this.setTone(tone, { phase: value }); } },
    ], tone => String(tone.index), tone => ({ noted: Boolean(tone.note) }));
    this.toneTable.enableRangeSelection();
    this.toneTable.chosen = key => { this.tone = key; this.showToneActions(); };
    const tonesPage = element("div", "addr-page");
    const toneBar = element("div", "addr-toolbar");
    this.frequencyUnits.root.classList.add("unit-picker");
    this.frequencyUnits.setChoices(FREQUENCY_UNITS.map(([unit]) => [unit, unit] as [Value, string]));
    this.frequencyUnits.value = this.frequencyUnit;
    toneBar.classList.add("addr-tone-toolbar");
    toneBar.append(this.addTone.root, this.removeTone.root, this.tonesOn.root, this.tonesOff.root, element("span", "row-label", "On amplitude"),
      this.idleOn.spin.root, element("span", "spacer"), this.fillButton.root, element("span", "row-label", "Frequency in"), this.frequencyUnits.root);
    tonesPage.append(toneBar, this.toneTable.root);
    this.fillStart = new NumberBox("Start", false, () => [0, null], () => 1);
    this.fillSpacing = new NumberBox("Spacing", false, () => [null, null], () => 0.1);
    this.fillFirst = new NumberBox("First tone", true, () => [0, (this.state?.limits.channels ?? 128) - 1], () => 1);
    this.fillCount = new NumberBox("Tones", true, () => [1, this.state?.limits.channels ?? 128], () => 1);
    this.fillStart.show(100); this.fillSpacing.show(1); this.fillFirst.show(0); this.fillCount.show(1);
    const fill = form("addr-popup-form");
    const startRow = row("Start", this.fillStart.spin.root), spacingRow = row("Spacing", this.fillSpacing.spin.root);
    this.fillLabels = [startRow.querySelector<HTMLElement>(".field-label")!, spacingRow.querySelector<HTMLElement>(".field-label")!];
    const fillActions = element("div", "form-actions");
    fillActions.append(command("Fill", () => {
      const [start, spacing, first, count] = [this.fillStart.value, this.fillSpacing.value, this.fillFirst.value, this.fillCount.value];
      if (start === null || spacing === null || first === null || count === null) return;
      this.fillPopup.close();
      const scale = this.frequencyScale();
      this.send("fill_frequencies", { awg: this.awg, start_hz: Math.round(start * scale), spacing_hz: Math.round(spacing * scale), first, count }, "Filling the frequencies…");
    }, { role: "primary" }).root);
    fill.append(startRow, spacingRow, row("First tone", this.fillFirst.spin.root), row("Tones", this.fillCount.spin.root), fillActions);
    this.fillPopup = new Popup(this.fillButton, fill, ["--addr-popup-min-w", "--addr-popup-min-h"]);
    // Shapes
    this.shapeTable = new TableView<Shape>([
      { key: "name", title: "Name", left: true, text: shape => shape.name, tip: shape => shape.name, fit: "a shape's name of some length", grow: 1 },
      { key: "source", title: "Source", left: true, text: shape => shape.source || "—", tip: shape => shape.source, grow: 1 },
      { key: "samples", title: "Points", text: shape => String(shape.samples_amplitude.length), fit: "00000" },
      // Typed: set_shape changes it (and nothing else); the device refuses a length off the card's 4 ns tick.
      { key: "sample", title: "Length per point (ns)", text: shape => String(shape.sample_ns), fit: "000000000", commit: (shape, text) => {
        const sample_ns = this.number(text, true);
        if (sample_ns !== null) this.send("set_shape", { name: shape.name, sample_ns }, "Changing the shape's length per point…");
      } },
      { key: "duration", title: "Duration", text: shape => timeText(shape.duration_ns * 1e-9), fit: TIME_TEXT_SAMPLE },
      { key: "used", title: "Used by", left: true, text: shape => shape.used_by.join(", ") || "—", tip: shape => shape.used_by.join("\n"), grow: 1 },
    ], shape => shape.name);
    this.shapeTable.chosen = key => { this.shape = key; this.show(); };
    const shapesPage = element("div", "addr-page");
    const shapeBar = element("div", "addr-toolbar");
    shapeBar.append(this.importShapeButton.root, this.renameShape.root, this.removeShape.root);
    this.shapeBox.root.classList.add("addr-shape");
    this.shapeBox.header.append(this.shapeSummary);
    this.shapeBox.body.append(this.shapeView.root);
    this.shapesSplit = new Splitter([this.shapeTable.root], [this.shapeBox.root],
      { share: "--addr-shapes-share", least: ["--addr-shapes-least", "--addr-shape-least"], title: "Drag to share the room between the library and the picked shape; double-click for the usual share" });
    shapesPage.append(shapeBar, this.shapesSplit.root);
    this.shapeSample = new NumberBox("Length per point (ns)", true, () => [1, null], () => this.tickNs());
    this.shapeName.type = "text";
    this.shapeName.spellcheck = false;
    this.shapeName.placeholder = "the file's name";
    const shape = form("addr-popup-form");
    const shapeActions = element("div", "form-actions");
    shapeActions.append(command("Import", () => {
      const [path, sample_ns] = [this.shapePath.value.trim(), this.shapeSample.value];
      if (!path || sample_ns === null) return;
      this.shapePopup.close();
      const name = this.shapeName.value.trim();
      this.send("import_shape", { path, sample_ns, ...(name ? { name } : {}) }, "Importing the shape…");
    }, { role: "primary" }).root);
    shape.append(row("File", this.shapePath.root), row("Length per point (ns)", this.shapeSample.spin.root), row("Name", this.shapeName), shapeActions);
    this.shapePopup = new Popup(this.importShapeButton, shape, ["--addr-popup-min-w", "--addr-popup-min-h"]);
    this.tabs.addPermanent("program", "Program", programPage);
    this.tabs.addPermanent("tones", "Tones", tonesPage);
    this.tabs.addPermanent("shapes", "Shapes", shapesPage);
    this.tabs.setCurrent("program");
    // The strip: what the editor says, and its commands.
    this.strip.trailing.append(this.revert.root, this.safe.root, this.trigger.root, this.triggerBoth.root, this.write.root);
    this.root.append(header, this.tabs.root, this.strip.root);
    ctx.transport.send({ action: "device_command", device, command: "editor_open" }, "Opening the Addressing Editor…");
  }

  private boardForm(): HTMLElement {
    const body = form("addr-board-form");
    body.append(row("Location", this.locationText));
    for (const [key, label] of [["card", "Card ID (this open)"], ["bus", "PCI bus (this open)"], ["opened", "Opened"], ["clock", "Reference clock"], ["temperature", "Temperature"]] as const) {
      const value = new Readout("", true);
      this.boardValues.set(key, value);
      body.append(row(label, value.root));
    }
    this.checksTitle.append(element("span", "", "To confirm on hardware"));
    const actions = element("div", "form-actions");
    actions.append(command("Refresh", () => this.send("refresh", {}, "Reading the card…"), { title: "Read the card's temperature and state again" }).root);
    body.append(this.checksTitle, this.checks, actions);
    return body;
  }

  private send(name: string, params: Record<string, unknown>, feedback?: string): number {
    this.refusal = "";
    return this.ctx.transport.send({ action: "device_command", device: this.device, command: `editor_${name}`, arguments: params }, feedback);
  }

  private output(): Output | undefined { return this.state?.awgs.find(output => output.awg === this.awg) ?? this.state?.awgs[0]; }
  private tonesOf(output: Output | undefined): Tone[] { return output?.tones ?? []; }
  private shapes(): Shape[] { return this.state?.shapes ?? []; }
  private frequencyScale(): number { return scaleOf(FREQUENCY_UNITS, this.frequencyUnit); }
  private timeScale(): number { return scaleOf(TIME_UNITS, this.timeUnitName); }
  /** One segment tick in ns, the catalogue's (the page is shown once it holds it; before, a box's stepper asks a step of 1). */
  private tickNs(): number { return this.catalog?.tick_ns ?? 1; }
  private number(text: string, integer: boolean): number | null {
    const value = Number(text);
    if (text === "" || !Number.isFinite(value)) { this.refusal = `Not a number: ${text}`; this.showStrip(); return null; }
    return integer ? Math.round(value) : value;
  }

  /** The program's rows: each block, its periods under it, each period's gates under it -- unless folded. */
  private entries(output: Output | undefined): Entry[] {
    const rows: Entry[] = [];
    const period = (item: Period, path: number[]): void => {
      const key = pathKey(path);
      rows.push({ kind: "period", key, path, item });
      if (!this.collapsed.has(key)) item.gates.forEach((gate, at) => rows.push({ kind: "gate", key: gateKey(path, at), path, gate: at, item: gate }));
    };
    (output?.program ?? []).forEach((item, at) => {
      if (!isBlock(item)) { period(item, [at]); return; }
      rows.push({ kind: "block", key: pathKey([at]), path: [at], item });
      if (!this.collapsed.has(pathKey([at]))) item.items.forEach((inner, number) => period(inner, [at, number]));
    });
    return rows;
  }

  /** A row's words in the # column: the device's numbering (its issues say "row 3, period 1, gate 2"). */
  private stepWords(entry: Entry): string {
    if (entry.kind === "gate") return `Gate ${entry.gate + 1}`;
    if (entry.kind === "block") return `${pathWords(entry.path)} · Repeat`;
    return `${pathWords(entry.path)} · ${isWait(entry.item) ? "Wait" : "Period"}`;
  }

  /** How long a row plays, as the compiler says (awgs[].durations): null where the draft does not settle it. */
  private lengthOf(entry: Entry): number | null {
    const lengths = this.output()?.durations ?? [];
    const top = lengths[entry.path[0]!];
    if (entry.kind === "block") return top?.duration_ns ?? null;
    const period = (entry.path.length === 2 ? (top as BlockLength | undefined)?.items?.[entry.path[1]!] : top as PeriodLength | undefined);
    return entry.kind === "gate" ? period?.gates?.[entry.gate] ?? null : period?.duration_ns ?? null;
  }

  /** A gate's tones by their names, in a check combo; a block's and a period's cell empty. */
  private tonesCell(entry: Entry, cell: HTMLElement, fresh: boolean): void {
    if (entry.kind !== "gate") { if (cell.dataset.kind !== "none") { cell.dataset.kind = "none"; cell.replaceChildren(); } return; }
    if (fresh || cell.dataset.kind !== "gate") {
      cell.dataset.kind = "gate";
      const combo = new CheckCombo("no tones");
      combo.edited = values => this.editGate(this.entryOf(cell), gate => { gate.tones = values.map(Number); });
      (cell as HTMLElement & { combo?: CheckCombo }).combo = combo;
      cell.replaceChildren(combo.root);
    }
    cell.dataset.path = entry.key;
    const combo = (cell as HTMLElement & { combo?: CheckCombo }).combo!;
    combo.set(this.tonesOf(this.output()).map(tone => ({ value: String(tone.index), label: toneName(tone) })), entry.item.tones.map(String));
    combo.disabled = !this.state?.open;
  }

  private shapeCell(entry: Entry, cell: HTMLElement, fresh: boolean): void {
    if (entry.kind !== "gate") { if (cell.dataset.kind !== "none") { cell.dataset.kind = "none"; cell.replaceChildren(); } return; }
    if (fresh || cell.dataset.kind !== "gate") {
      cell.dataset.kind = "gate";
      const combo = new ComboBox(value => { if (value !== null) this.editGate(this.entryOf(cell), gate => { gate.shape = String(value); }); }, "no shape");
      (cell as HTMLElement & { combo?: ComboBox }).combo = combo;
      cell.replaceChildren(combo.root);
    }
    cell.dataset.path = entry.key;
    const combo = (cell as HTMLElement & { combo?: ComboBox }).combo!;
    const names = this.shapes().map(shape => shape.name);
    combo.setChoices([...names, ...(entry.item.shape && !names.includes(entry.item.shape) ? [entry.item.shape] : [])].map(name => [name, name] as [Value, string]));
    combo.value = entry.item.shape || null;
    combo.disabled = !this.state?.open;
  }

  private entryOf(cell: HTMLElement): Entry | undefined { return this.entries(this.output()).find(entry => entry.key === cell.dataset.path); }

  // ------------------------------------------------------------- intents
  private chooseOutput(awg: number): void { this.awg = awg; this.gate = this.tone = null; this.toneTable.pick(null); this.show(); }

  /** The whole program sent again with one change (the device takes the program whole). */
  private setProgram(change: (items: Item[]) => void): void {
    const output = this.output();
    if (!output) return;
    const items = clone(output.program);
    change(items);
    // The device takes the program as JSON text (its command schema has no free-form array).
    this.send("set_program", { awg: output.awg, items: JSON.stringify(items) });
  }

  /** The list a period stands in (the program's, or its block's) and its place there. */
  private static periodList(items: Item[], path: readonly number[]): [Item[], number] {
    return path.length === 1 ? [items, path[0]!] : [(items[path[0]!] as Block).items, path[1]!];
  }

  private editPeriod(path: readonly number[], change: (period: Period) => void): void {
    this.setProgram(items => { const [list, at] = AddressingEditorWindow.periodList(items, path); change(list[at] as Period); });
  }

  private editGate(entry: Entry | undefined, change: (gate: Gate) => void): void {
    if (entry?.kind !== "gate") return;
    this.editPeriod(entry.path, period => { const gate = period.gates[entry.gate]; if (gate) change(gate); });
  }

  private editBlock(at: number, change: (block: Block) => void): void {
    this.setProgram(items => { const block = items[at]; if (block && isBlock(block)) change(block); });
  }

  private picked(): Entry | undefined { return this.entries(this.output()).find(entry => entry.key === this.gate); }

  /** A period (or a wait) after the picked row's period -- in its block when it is a block's -- or after the picked
   * block, else at the end. */
  private addPeriodAfter(wait: boolean): void {
    // A new wait has no length: a draft (the device lists it) until the operator types one in its Duration cell.
    const period: Period = wait ? { gates: [] } : { gates: [newGate(this.shapes()[0]?.name ?? "")] };
    const entry = this.picked();
    this.setProgram(items => {
      if (entry && entry.kind !== "block" && entry.path.length === 2) {
        const [at, inner] = entry.path as [number, number];
        (items[at] as Block).items.splice(inner + 1, 0, period);
        this.gate = pathKey([at, inner + 1]);
      } else {
        const at = entry ? entry.path[0]! + 1 : items.length;
        items.splice(at, 0, period);
        this.gate = pathKey([at]);
      }
    });
  }

  /** A gate in the picked period (after the picked gate; a wait becomes a period, its length its gates'). */
  private addGateTo(): void {
    const entry = this.picked();
    if (!entry || entry.kind === "block") return;
    const gate = newGate(this.shapes()[0]?.name ?? "");
    this.editPeriod(entry.path, period => {
      const at = entry.kind === "gate" ? entry.gate + 1 : period.gates.length;
      period.gates.splice(at, 0, gate);
      delete period.duration_ns;
      this.collapsed.delete(pathKey(entry.path));
      this.gate = gateKey(entry.path, at);
    });
  }

  /** A period of the program becomes a block repeating it (twice); a block gives its periods back to the program. */
  private groupOrUngroup(): void {
    const entry = this.picked();
    if (!entry || entry.kind === "gate" || entry.path.length !== 1) return;
    const at = entry.path[0]!;
    this.setProgram(items => {
      const item = items[at]!;
      if (isBlock(item)) items.splice(at, 1, ...item.items);
      else items.splice(at, 1, { repeat: 2, items: [item] });
    });
    this.gate = pathKey([at]);
  }

  /** The list the picked row stands in (a gate's period's gates, a period's program or block, a block's program),
   * its place there, and the key a row at another place there has. */
  private placeOf(items: Item[], entry: Entry): [unknown[], number, (at: number) => string] {
    if (entry.kind === "gate") {
      const [list, at] = AddressingEditorWindow.periodList(items, entry.path);
      return [(list[at] as Period).gates, entry.gate, to => gateKey(entry.path, to)];
    }
    if (entry.path.length === 2) return [(items[entry.path[0]!] as Block).items, entry.path[1]!, to => pathKey([entry.path[0]!, to])];
    return [items, entry.path[0]!, to => pathKey([to])];
  }

  private move(step: number): void {
    const entry = this.picked();
    if (!entry) return;
    this.setProgram(items => {
      const [list, at, key] = this.placeOf(items, entry), to = at + step;
      if (to < 0 || to >= list.length) return;
      [list[at], list[to]] = [list[to], list[at]];
      this.gate = key(to);
    });
  }

  private copy(): void {
    const entry = this.picked();
    if (!entry) return;
    this.setProgram(items => {
      const [list, at, key] = this.placeOf(items, entry);
      list.splice(at + 1, 0, clone(list[at]));
      this.gate = key(at + 1);
    });
  }

  private removeEntry(): void {
    const entry = this.picked();
    if (!entry) return;
    this.setProgram(items => {
      const [list, at] = this.placeOf(items, entry);
      list.splice(at, 1);
      this.gate = null;
    });
  }

  private newTone(): void {
    const tones = this.tonesOf(this.output());
    const index = tones.length ? Math.max(...tones.map(tone => tone.index)) + 1 : 0;
    this.tone = String(index);
    // A new tone is silent: no frequency, idle 0 (dark), no phase, no label.
    this.setTone({ index, frequency_hz: 0, idle: 0, idle_mode: "off", idle_custom: 0, phase: 0, label: "", note: null }, {});
  }

  private idleModeCell(tone: Tone, cell: HTMLElement, fresh: boolean): void {
    const host = cell as HTMLElement & { modes: Segmented };
    if (fresh) {
      host.modes = new Segmented(value => {
        const current = this.output()?.tones.find(item => item.index === tone.index);
        if (current && value !== current.idle_mode && (value === "off" || value === "on" || value === "custom")) this.setTone(current, { idle_mode: value });
      }, `Tone ${tone.index} outside gates`);
      host.modes.setChoices([["off", "Off"], ["on", "On"], ["custom", "Custom"]]);
      cell.append(host.modes.root);
    }
    host.modes.setCurrent(tone.idle_mode);
    host.modes.disabled = !this.state?.open;
  }

  private toneRow(tone: Tone, change: Partial<Tone>): Omit<Tone, "note"> {
    const { index, frequency_hz, idle_mode, idle_custom, phase, label } = { ...tone, ...change };
    const idle = idle_mode === "off" ? 0 : idle_mode === "on" ? this.output()!.idle_on : idle_custom;
    return { index, frequency_hz, idle, idle_mode, idle_custom, phase, label };
  }

  private setTone(tone: Tone, change: Partial<Tone>): void {
    this.send("set_tones", { awg: this.awg, tones: [this.toneRow(tone, change)] });
  }

  private selectedTones(): Tone[] {
    return this.tonesOf(this.output()).filter(tone => this.toneTable.selection.has(String(tone.index)));
  }

  private switchTones(mode: IdleMode): void {
    const tones = this.selectedTones().map(tone => this.toneRow(tone, { idle_mode: mode }));
    if (tones.length) this.send("set_tones", { awg: this.awg, tones });
  }

  private async removeTones(): Promise<void> {
    const output = this.output(), selected = this.selectedTones().map(tone => tone.index);
    if (!output || !selected.length) return;
    const uses: string[] = [];
    output.program.forEach((item, row) => {
      const periods = isBlock(item) ? item.items : [item];
      periods.forEach((period, at) => period.gates.forEach((gate, number) => {
        const used = gate.tones.filter(tone => selected.includes(tone));
        if (used.length) uses.push(`Row ${row + 1}${isBlock(item) ? `, period ${at + 1}` : ""}, gate ${number + 1}: ${used.join(", ")}`);
      }));
    });
    if (uses.length && !await confirm(`Remove ${selected.length === 1 ? "tone" : "tones"} from ${output.label}?`,
      `These gates reference the selected tones. Update their tone assignments before writing to the card.\n\n${uses.join("\n")}`, { confirmText: "Remove" })) return;
    this.send("set_tones", { awg: output.awg, tones: selected.map(index => ({ index, remove: true })) });
  }

  private showToneActions(): void {
    const disabled = !this.state?.open || !this.toneTable.selection.size;
    this.removeTone.disabled = this.tonesOn.disabled = this.tonesOff.disabled = disabled;
  }

  private async rename(): Promise<void> {
    if (this.shape === null) return;
    const name = await prompt("Rename shape", "Name", this.shape);
    if (name && name.trim() && name.trim() !== this.shape) this.send("set_shape", { name: this.shape, new_name: name.trim() }, "Renaming the shape…");
  }

  /** A file's Browse…: the dialog's caption and filter as the editor's catalogue names them. */
  private async browse(edit: PathEdit, file: "import_csv" | "import_shape"): Promise<void> {
    const spec = this.catalog!.files[file];
    const path = await this.ctx.transport.choosePath({ title: spec.title, filter: spec.filter, start: edit.value });
    if (path) edit.value = path;
  }

  /** An import's popup, its length box at the chosen output's derived resolution (the card's tick when it has none). */
  private openAtSegment(popup: Popup, box: NumberBox): void {
    const output = this.output();
    if (!popup.open && output) box.show(this.state?.grid_ns || this.tickNs());
    popup.toggle();
  }

  /** Open configuration… / Save configuration…: the window's file dialog (its caption and filter the catalogue's),
   * opening at the last file here, else at the catalogue's name in the workspace. */
  private async configFile(save: boolean): Promise<void> {
    const spec = this.catalog!.files[save ? "save_config" : "open_config"];
    const path = await this.ctx.transport.choosePath({ title: spec.title, filter: spec.filter, start: this.configPath || spec.name, ...(save ? { save: true } : {}) });
    if (!path) return;
    this.configPath = path;
    this.send(save ? "save_config" : "open_config", { path }, save ? "Saving the configuration…" : "Opening the configuration…");
  }

  private fileMenu(): void {
    new Menu([
      { label: "Import vendor CSV…", title: "Read a vendor CSV table into this output: its tones, a shape for each sequence, a gate for each", action: () => this.openAtSegment(this.csvPopup, this.csvSegment) },
      { label: "Export for vendor software…", title: "Write this output's compiled program as the vendor software's CSV table", action: () => void this.exportCsv() },
    ]).openBelow(this.fileButton.root);
  }

  private async exportCsv(): Promise<void> {
    const label = this.output()?.label ?? `AWG${this.awg}`;
    const spec = this.catalog!.files.export_csv;
    const path = await this.ctx.transport.choosePath({ title: `${spec.title} · ${label}`, filter: spec.filter, start: spec.name, save: true });
    if (path) this.send("export_csv", { awg: this.awg, path }, "Exporting the vendor table…");
  }

  // ------------------------------------------------------------- state
  update(state: State): void {
    const device = (this.ctx.latest.devices as DeviceRow[] | undefined)?.find(item => item.instance_id === this.device);
    const title = `${device?.role ?? this.device} Addressing Editor`;
    if (title !== this.named) { this.named = title; document.title = title; }
    if (state.error && state.request && !(this.state?.error && state.error.endsWith(this.state.error))) this.refusal = state.error;
    const message = state.addressing_editor as Notice | undefined;
    if (message && message.device === this.device && message.notice) {
      if (message.notice.catalog) this.catalog = message.notice.catalog;
      this.state = message.notice.state;
      this.refusal = "";
    }
    this.show();
  }

  ready(): boolean { return Boolean(this.refusal) || (this.state !== null && this.catalog !== null); }

  status(): void { this.showStrip(); }

  private show(): void {
    const state = this.state;
    this.showStrip();
    if (!state || !this.catalog) return;
    const outputs = state.awgs;
    this.outputs.setChoices(outputs.map(output => [output.awg, output.label] as [Value, string]));
    if (!outputs.some(output => output.awg === this.awg) && outputs[0]) this.awg = outputs[0].awg;
    this.outputs.setCurrent(this.awg);
    this.outputs.disabled = !outputs.length;
    const output = this.output(), live = state.open, compiled = output?.compiled ?? null;
    const scanning = state.scan_awg != null;
    const scanningOutput = scanning && output?.awg === state.scan_awg;
    const scanLabel = scanning ? `Temporary tone scan on AWG${state.scan_awg}` : "";
    const over = (item: Output): boolean => item.compiled.peak_sum > item.amplitude_limit;
    // Header: where the output stands, and the card.
    if (output) {
      // Each start plays the gates once; outside them every tone holds its idle level (the card has no looping).
      const stands = !live ? "card not open" : scanningOutput ? "temporary tone scan" : output.safe || state.safe ? "all off"
        : output.started ? "started (plays once)"
        : output.armed ? `armed, waiting for ${output.trigger_input}; plays its gates once per start` : "not armed";
      const periods = output.program.reduce((sum, item) => sum + (isBlock(item) ? item.items.length : 1), 0);
      setElided(this.headline, `${this.tonesOf(output).length} tones · ${periods} period${periods === 1 ? "" : "s"} · ${stands}${state.dirty ? " · the draft differs from the card" : ""}`);
      setState(this.dot, !live || state.error ? "error" : scanningOutput ? "running" : output.safe || state.safe ? "warning" : output.started || output.armed ? "running" : "idle");
      this.dot.title = stands;
    }
    this.showBoard(state);
    // Program: its rows, its timing and what it compiles to, the lanes.
    this.timeUnits.value = this.timeUnitName;
    this.program.titles({ duration: `Duration (${this.timeUnitName})` });
    const entries = this.entries(output);
    if (this.gate !== null && !entries.some(entry => entry.key === this.gate)) this.gate = null;
    this.program.setRows(entries, this.gate);
    this.program.disabled = !live;
    const entry = this.picked();
    this.group.text = entry?.kind === "block" ? "Ungroup" : "Repeat";
    this.group.title = entry?.kind === "block" ? "Give this block's periods back to the program" : "Repeat this period as a block (one level: a block holds periods)";
    this.addPeriod.disabled = this.addWait.disabled = !live || !output;
    this.addGate.disabled = !live || !entry || entry.kind === "block";
    this.group.disabled = !live || !entry || entry.kind === "gate" || entry.path.length !== 1;
    for (const button of [this.up, this.down, this.duplicate, this.remove]) button.disabled = !live || !entry;
    this.fileButton.disabled = !live || !output;
    this.openConfig.disabled = this.saveConfig.disabled = !live;
    const fact = (key: string, text: string): void => { const readout = this.facts.get(key); if (readout) readout.text = text; };
    if (compiled && output) {
      fact("duration", timeText(compiled.duration_ns * 1e-9));
      fact("segments", `${compiled.segments_used} / ${compiled.segments_limit}`);
      fact("resolution", state.grid_ns ? `${timeText(state.grid_ns * 1e-9)} (${state.grid_set_by})` : "—");
      const where = compiled.peak_segment === null ? "before the trigger" : `segment ${compiled.peak_segment}`;
      fact("peak", `${compiled.peak_sum} / ${output.amplitude_limit}, ${where}`);
      const peak = this.facts.get("peak")!.root;
      peak.classList.toggle("error", over(output));
      this.peakLabel.classList.toggle("error", over(output));
      setTitle(peak, `The largest sum of the tones' amplitudes over the segments (and before the trigger), against the card's ${output.amplitude_limit}`);
    } else for (const key of this.facts.keys()) fact(key, "—");
    // The issues' place is always there, two lines high (more scroll), so issues coming and going never move the lanes.
    const issues = compiled?.issues ?? [];
    if (JSON.stringify(issues) !== this.issues.dataset.words) {
      this.issues.dataset.words = JSON.stringify(issues);
      this.issues.replaceChildren(...(issues.length ? issues.map(issue => { const line = element("p", "ink addr-issue", issue); line.dataset.state = "error"; line.title = issue; return line; })
        : [element("p", "note addr-issue", compiled ? "No issues: the program compiles." : "")]));
    }
    this.showLanes(output);
    // Tones
    const tones = this.tonesOf(output);
    this.frequencyUnits.value = this.frequencyUnit;
    this.toneTable.titles({ frequency: `Frequency (${this.frequencyUnit})` });
    if (this.tone !== null && !tones.some(tone => String(tone.index) === this.tone)) this.tone = null;
    this.toneTable.setRows(tones, this.tone);
    this.toneTable.disabled = !live;
    this.addTone.disabled = this.fillButton.disabled = !live || !output;
    this.showToneActions();
    if (output) this.idleOn.show(output.idle_on);
    this.idleOn.disabled = !live || !output;
    this.fillLabels.forEach((label, index) => setText(label, `${index ? "Spacing" : "Start"} (${this.frequencyUnit})`));
    // Shapes
    const shapes = this.shapes();
    if (this.shape !== null && !shapes.some(shape => shape.name === this.shape)) this.shape = null;
    if (this.shape === null && shapes[0]) this.shape = shapes[0].name;
    this.shapeTable.titles();
    this.shapeTable.setRows(shapes, this.shape);
    this.shapeTable.disabled = !live;
    const chosen = shapes.find(shape => shape.name === this.shape);
    const uses = chosen?.used_by ?? [];
    this.importShapeButton.disabled = !live;
    this.renameShape.disabled = !live || !chosen;
    this.removeShape.disabled = !live || !chosen;
    this.removeShape.title = uses.length ? `Remove this shape from the library: ${uses.join(", ")} will have no shape (a draft, not written) until given one` : "Remove this shape from the library";
    this.showShape(chosen);
    // The strip's commands: Write is held while an output does not compile, or its peak sum is over the limit.
    const held = outputs.filter(item => !item.compiled.ok || over(item));
    const writable = state.write_enabled && !scanning;
    this.write.disabled = !writable;
    this.write.setDirty(writable && state.dirty);
    this.write.title = !live ? "The card is not open" : scanning ? `${scanLabel}. Wait for it to finish before writing to the card.` : held.length
      ? held.map(item => `${item.label}: ${item.compiled.issues[0] ?? `peak amplitude sum ${item.compiled.peak_sum} is over ${item.amplitude_limit}`}`).join("\n")
      : "Write both outputs' programs to the card and wait for the trigger; this becomes the device's saved configuration";
    this.revert.disabled = !live || !state.dirty;
    this.safe.disabled = !live;
    // Trigger once plays what the output holds armed (SPEC §7.10); an output not armed has nothing to play.
    this.trigger.disabled = !live || scanningOutput || !output?.armed;
    this.trigger.title = scanningOutput ? scanLabel : output && !output.armed ? `${output.label} is not armed: Write to card arms it`
      : `Start ${output?.label ?? "the output"}'s sequence from the computer (a test; the experiment triggers it by hardware); it plays its gates once`;
    // Trigger both starts both outputs at once, as the both-outputs trigger input does; something must be armed.
    const armed = outputs.filter(item => item.armed);
    this.triggerBoth.disabled = !live || scanning || !armed.length;
    this.triggerBoth.title = scanning ? `${scanLabel}. Wait for it to finish before triggering both outputs.` : !armed.length ? "No output is armed: Write to card arms them"
      : "Start both outputs' sequences at once from the computer, as DIO6 does (a test); each plays its gates once";
  }

  /** Every tone the program uses, a lane each; each gate where it landed, drawn as its shape at its scale (one
   * height for the whole output), its parameters in its tooltip; a click on one picks its row. */
  private showLanes(output: Output | undefined): void {
    const shapes = new Map(this.shapes().map(shape => [shape.name, shape]));
    const tones = new Map(this.tonesOf(output).map(tone => [tone.index, tone]));
    const spans = (output?.lanes ?? []).flatMap(lane => lane.spans);
    const top = Math.max(1, ...spans.map(span => Math.abs(span.scale)));
    const end = Math.max(output?.compiled.duration_ns ?? 0, ...spans.map(span => span.end_ns), 1);
    // A lane for each tone the program uses.
    const lanes: Lane[] = (output?.lanes ?? []).filter(lane => lane.spans.length).map(lane => {
      const tone = tones.get(lane.tone);
      return {
        key: String(lane.tone), label: tone ? toneName(tone) : String(lane.tone),
        items: lane.spans.map(span => ({
          key: gateKey(span.period_path, span.gate), start: span.start_ns * 1e-9, end: span.end_ns * 1e-9, samples: shapes.get(span.shape)?.samples_amplitude ?? [1],
          height: Math.abs(span.scale) / top,
          tip: `${pathWords(span.period_path)}, gate ${span.gate + 1} · ${span.shape} · scale ${span.scale} · phase ${span.phase} · ${timeText(span.start_ns * 1e-9)} to ${timeText(span.end_ns * 1e-9)}`,
        })),
      };
    });
    this.lanes.set(lanes, end * 1e-9, this.gate);
  }

  /** The picked shape: its amplitude samples, and its phase codes when it has them, over its own duration. */
  private showShape(shape: Shape | undefined): void {
    this.shapeBox.title = shape ? shape.name : "Shape";
    setElided(this.shapeSummary, shape ? `${shape.samples_amplitude.length} points × ${timeText(shape.sample_ns * 1e-9)} per point${shape.source ? ` · from ${shape.source}` : ""}` : "No shape yet: Import shape…");
    if (!shape) { this.shapeView.set([], 1, null); return; }
    const span = shape.duration_ns * 1e-9;
    const phases = shape.samples_phase;
    const reach = phases?.length ? Math.max(1, ...phases.map(Math.abs)) : 1;
    this.shapeView.set([
      { key: "amplitude", label: "Amplitude (0 to 1)", items: [{ key: "amplitude", start: 0, end: span, samples: shape.samples_amplitude, height: 1, tip: `${shape.samples_amplitude.length} points` }] },
      ...(phases?.length ? [{ key: "phase", label: `Phase (to ${reach} code)`, items: [{ key: "phase", start: 0, end: span, samples: phases.map(value => Math.abs(value) / reach), height: 1, tip: "phase codes" }] }] : []),
    ], span, null);
  }

  private showBoard(state: EditorState): void {
    const board = state.board;
    const value = (key: string, text: string): void => { const readout = this.boardValues.get(key); if (readout) readout.text = text; };
    if (this.locationText.title !== board.location) {
      this.locationText.title = board.location;
      // Each hop of the path with "#" kept on it, and a line break offered after it (no character is added).
      this.locationText.replaceChildren(...board.location.split("#").flatMap((hop, index, hops) =>
        index < hops.length - 1 ? [document.createTextNode(`${hop}#`), document.createElement("wbr")] : [document.createTextNode(hop)]));
    }
    value("card", board.card_id);
    value("bus", String(board.bus));
    value("opened", board.opened ? "Yes" : "No");
    value("clock", `${board.clock_mode} · ${board.clock_mhz} MHz`);
    value("temperature", board.temperature_c === null ? "no reading" : `${board.temperature_c.toFixed(1)} °C`);
    const checks = state.hardware_checks, words = checks;
    if (JSON.stringify(words) !== this.checks.dataset.words) {
      this.checks.dataset.words = JSON.stringify(words);
      this.checks.replaceChildren(...words.map(text => element("p", "note wrap addr-check", text)));
    }
    this.checksTitle.hidden = !checks.length;
    this.boardButton.text = `Card ${board.card_id}${board.temperature_c === null ? "" : ` · ${board.temperature_c.toFixed(1)} °C`}`;
  }

  private showStrip(): void {
    const state = this.state;
    const idle: [string, StatusWord] = state ? (state.error ? [state.error, "error"] : [state.status, state.status_word]) : ["Opening the Addressing Editor…", "task"];
    const [text, word] = this.refusal ? [this.refusal, "error" as StatusWord] : queueStatus(this.ctx.transport, idle);
    this.strip.show(text, word);
  }
}

export const addressingEditor = (device: string) => (ctx: ViewContext): View => new AddressingEditorWindow(ctx, device);
