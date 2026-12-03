// "<role> Addressing Editor" (an addressing card's Control): the header chooses
// the output (AWG0, AWG1) and says how the card stands (its Board popup: the
// card, its clock, its tone mode, its temperature, what is still to confirm on
// hardware); the Program page is the output's gate program -- a table of gates
// (tones, shape, scale, phase, gap, with previous) and one level of repeat
// blocks, its timing and what it compiles to (duration, segments, resolution,
// peak amplitude sum, issues), and every tone's lane on one time axis with the
// gates drawn as their shapes; the Tones page is the tone table; the Shapes
// page the shape library.  The strip under them says the editor's status, with
// Revert, All off, Trigger once, Trigger both and Write to card.  The configuration, its
// compilation, its rules and the card are the device's (its editor_* commands,
// its `addressing_editor` notice); this page draws what the notice states and
// sends what the operator does -- it compiles and checks nothing.
import {
  CheckCombo, ComboBox, GroupBox, LaneView, Menu, PathEdit, TableView, Popup, Readout, readoutText, Segmented, StatusStrip, TabWidget, command, element, form, frame,
  prompt, row, ruledList, setElided, setState, setText, setTitle, spinBox, statusDot, summary, switchButton, setChecked, timeText,
  type Lane, type SpinBox, type StatusWord, type Value, type Command as Button,
} from "../fluent/index.js";
import type { State } from "../protocol.js";
import { queueStatus, type View, type ViewContext } from "../shell.js";
import type { DeviceRow } from "../workbench.js";

// ------------------------------------------------------------------ the contract (SPEC §1.2, §4.0)
/** One tone: its frequency (whole Hz), its idle (the amplitude code it plays before the trigger, and all the time when
 * no gate plays it; 0 keeps it dark), its initial phase code, its label ("" for none), and what an import could not
 * take of it (`note`). */
type Tone = { index: number; frequency_hz: number; idle: number; phase: number; label: string; note: string | null };
/** A shape of the card's library (both outputs share it): its normalized amplitude samples, its phase codes or none,
 * each sample's length, its whole length, and the gates that use it (as the device names them). */
type Shape = { name: string; samples_amplitude: number[]; samples_phase: number[] | null; sample_ns: number; duration_ns: number; source: string; used_by: string[] };
type Gate = { tones: number[]; shape: string; scale: number; phase: number; gap_ns: number; with_previous: boolean };
type Block = { repeat: number; items: Gate[] };
type Item = Gate | Block;
/** One gate where it landed on one tone, for the lanes. */
type Span = { start_ns: number; end_ns: number; shape: string; scale: number; phase: number; item_path: number[] };
type Compiled = { ok: boolean; issues: string[]; duration_ns: number; segments_used: number; segments_limit: number; peak_sum: number; peak_segment: number | null };
type Output = {
  awg: number; label: string; trigger_input: string; tones: Tone[]; program: Item[]; compiled: Compiled;
  lanes: { tone: number; spans: Span[] }[]; amplitude_limit: number; armed: boolean; playing: boolean; safe: boolean;
  /** How the output plays once started: its sequence once, or repeated until All off. */
  repeat: "once" | "forever";
};
/** The card: its PCI location (which card it is), this open's id ("0x130000") and bus, its clock, its tone mode, its
 * temperature (null: no reading, as a card answering 0 K gives). */
type Board = { location: string; card_id: string; bus: number; opened: boolean; clock_mode: string; clock_mhz: number; temperature_c: number | null };
type EditorState = {
  open: boolean; status: string; status_word: StatusWord; error: string | null; dirty: boolean; safe: boolean; write_enabled: boolean;
  board: Board; awgs: Output[]; shapes: Shape[]; limits: { channels: number }; hardware_checks: string[];
  /** The card's one segment length, both outputs' (0: no sequence), and what set it. */
  grid_ns: number; grid_set_by: string;
};
/** A file the editor reads or writes: its dialog's caption, its filter, its name. */
type FileSpec = { name: string; filter: string; title: string };
/** What the editor offers besides its state (its first notice carries it): one segment tick in ns, its files. */
type Catalog = { tick_ns: number; files: Record<"import_csv" | "export_csv" | "import_shape", FileSpec> };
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
/** One row of the program table: a gate (at the top level or in a block) or a block, by its path. */
type Entry = { key: string; path: number[]; item: Item; child: boolean };
const pathKey = (path: readonly number[]): string => path.join(".");
const pathWords = (path: readonly number[]): string => path.map(at => at + 1).join(".");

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
  private gate: string | null = null;
  private tone: string | null = null;
  private shape: string | null = null;
  private collapsed = new Set<string>();
  // header
  private dot = statusDot();
  private outputs = new Segmented(value => this.chooseOutput(Number(value)));
  private headline = summary();
  // How the chosen output plays once started (Program page, beside its summary).
  private repeatChoice = new Segmented(value => this.send("set_repeat", { awg: this.awg, repeat: String(value) }, "Setting the playback…"));
  private boardButton: Button = command("Card", () => this.boardPopup.toggle(), { reserve: ["Card 0x000000 · -000.0 °C"], title: "The card: its bus, clock, tone mode, temperature and what is to confirm on hardware" });
  private boardPopup: Popup;
  private boardValues = new Map<string, Readout>();
  /** The card's location in full (it names the card): wrapping, a line break offered after each `#` of the path. */
  private locationText = readoutText();
  private checks = ruledList("addr-checks");
  private checksTitle = element("div", "section-title");
  private tabs = new TabWidget();
  // Program
  private program: TableView<Entry>;
  private addGate: Button = command("Add gate", () => this.addAfter());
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
  // Tones
  private toneTable: TableView<Tone>;
  private frequencyUnits = new ComboBox(value => { this.frequencyUnit = String(value); this.show(); });
  private addTone: Button = command("Add tone", () => this.newTone());
  private removeTone: Button = command("Remove tone", () => { if (this.tone !== null) this.send("set_tones", { awg: this.awg, tones: [{ index: Number(this.tone), remove: true }] }); }, { role: "destructive" });
  private fillButton: Button = command("Fill frequencies…", () => this.fillPopup.toggle(), { title: "Give a run of tones frequencies a spacing apart" });
  private fillPopup: Popup;
  private fillLabels: HTMLElement[] = [];
  private fillStart: NumberBox;
  private fillSpacing: NumberBox;
  private fillFirst: NumberBox;
  private fillCount: NumberBox;
  // Shapes
  private shapeTable: TableView<Shape>;
  private importShapeButton: Button = command("Import shape…", () => this.openAtSegment(this.shapePopup, this.shapeSample), { title: "Read a shape from a text file: one sample a line, its amplitude (0 to 1) and optionally its phase code" });
  private renameShape: Button = command("Rename…", () => void this.rename());
  private removeShape: Button = command("Remove", () => { if (this.shape !== null) this.send("remove_shape", { name: this.shape }, "Removing the shape…"); }, { role: "destructive" });
  private shapePopup: Popup;
  private shapePath = new PathEdit(() => {}, () => void this.browse(this.shapePath, "import_shape"));
  private shapeSample: NumberBox;
  private shapeName = element("input");
  private shapeView = new LaneView({ fill: true });
  private shapeBox = new GroupBox("Shape");
  private shapeSummary = summary();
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
    header.append(identity, this.outputs.root, this.headline, this.boardButton.root);
    this.boardPopup = new Popup(this.boardButton, this.boardForm(), ["--addr-board-min-w", "--addr-board-min-h"]);
    // Program
    this.program = new TableView<Entry>([
      { key: "at", title: "#", text: entry => pathWords(entry.path), fit: CODE_SAMPLE },
      { key: "tones", title: "Tones", left: true, control: (entry, cell, fresh) => this.tonesCell(entry, cell, fresh), width: "var(--signal-combo-w)", grow: 2 },
      { key: "shape", title: "Shape", left: true, control: (entry, cell, fresh) => this.shapeCell(entry, cell, fresh), width: "var(--kind-combo-w)", grow: 1 },
      { key: "scale", fit: CODE_SAMPLE, editable: entry => !isBlock(entry.item), title: "Scale (code)", text: entry => isBlock(entry.item) ? "" : code(entry.item.scale),
        commit: (entry, text) => this.editGate(entry, gate => { gate.scale = this.number(text, true) ?? gate.scale; }) },
      { key: "phase", fit: CODE_SAMPLE, editable: entry => !isBlock(entry.item), title: "Phase (code)", text: entry => isBlock(entry.item) ? "" : code(entry.item.phase),
        commit: (entry, text) => this.editGate(entry, gate => { gate.phase = this.number(text, true) ?? gate.phase; }) },
      { key: "gap", fit: TIME_SAMPLE, editable: entry => !isBlock(entry.item), title: "Gap (µs)", text: entry => isBlock(entry.item) ? "" : inUnit(entry.item.gap_ns, this.timeScale()),
        commit: (entry, text) => this.editGate(entry, gate => { const value = this.number(text, false); if (value !== null) gate.gap_ns = Math.round(value * this.timeScale()); }) },
      { key: "previous", title: "With previous", left: true, control: (entry, cell, fresh) => this.previousCell(entry, cell, fresh), grow: 1 },
    ], entry => entry.key, entry => ({ block: isBlock(entry.item), child: entry.child, previous: !isBlock(entry.item) && entry.item.with_previous }));
    this.program.chosen = key => { this.gate = key; this.lanes.reveal(key); this.show(); };
    this.program.root.classList.add("addr-program");
    const programPage = element("div", "addr-page");
    const edits = element("div", "addr-toolbar");
    this.timeUnits.root.classList.add("unit-picker");
    this.timeUnits.setChoices(TIME_UNITS.map(([unit]) => [unit, unit] as [Value, string]));
    this.timeUnits.value = this.timeUnitName;
    edits.append(this.addGate.root, this.group.root, this.up.root, this.down.root, this.duplicate.root, this.remove.root, element("span", "spacer"),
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
    this.lanes.picked = key => { this.gate = key; this.program.pick(key); this.show(); };
    this.repeatChoice.setChoices([["once", "Once"], ["forever", "Forever"]]);
    timing.prepend(element("span", "row-label", "Playback"), this.repeatChoice.root);
    programPage.append(edits, this.program.root, timing, this.issues, lanesCard);
    // Tones
    this.toneTable = new TableView<Tone>([
      { key: "index", title: "Tone", text: tone => String(tone.index), fit: "000" },
      { key: "label", title: "Label", left: true, fit: "a tone's label of some length", grow: 1, text: tone => tone.label, commit: (tone, text) => this.setTone(tone, { label: text }) },
      { key: "frequency", title: "Frequency (MHz)", fit: FREQUENCY_SAMPLE, text: tone => inUnit(tone.frequency_hz, this.frequencyScale()), commit: (tone, text) => {
        const value = this.number(text, false);
        if (value !== null) this.setTone(tone, { frequency_hz: Math.round(value * this.frequencyScale()) });
      } },
      { key: "idle", title: "Idle (before trigger)", fit: CODE_SAMPLE, text: tone => code(tone.idle), commit: (tone, text) => this.toneNumber(tone, "idle", text) },
      { key: "phase", title: "Initial phase (code)", fit: CODE_SAMPLE, text: tone => code(tone.phase), commit: (tone, text) => this.toneNumber(tone, "phase", text) },
      { key: "note", title: "Note", left: true, text: tone => tone.note ?? "", tip: tone => tone.note ?? "", grow: 2 },
    ], tone => String(tone.index), tone => ({ noted: Boolean(tone.note) }));
    this.toneTable.chosen = key => { this.tone = key; this.show(); };
    const tonesPage = element("div", "addr-page");
    const toneBar = element("div", "addr-toolbar");
    this.frequencyUnits.root.classList.add("unit-picker");
    this.frequencyUnits.setChoices(FREQUENCY_UNITS.map(([unit]) => [unit, unit] as [Value, string]));
    this.frequencyUnits.value = this.frequencyUnit;
    toneBar.append(this.addTone.root, this.removeTone.root, this.fillButton.root, element("span", "spacer"), element("span", "row-label", "Frequency in"), this.frequencyUnits.root);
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
      { key: "samples", title: "Samples", text: shape => String(shape.samples_amplitude.length), fit: "00000" },
      { key: "sample", title: "Sample length", text: shape => timeText(shape.sample_ns * 1e-9), fit: TIME_TEXT_SAMPLE },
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
    shapesPage.append(shapeBar, this.shapeTable.root, this.shapeBox.root);
    this.shapeSample = new NumberBox("Sample length (ns)", true, () => [1, null], () => this.tickNs());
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
    shape.append(row("File", this.shapePath.root), row("Sample length (ns)", this.shapeSample.spin.root), row("Name", this.shapeName), shapeActions);
    this.shapePopup = new Popup(this.importShapeButton, shape, ["--addr-popup-min-w", "--addr-popup-min-h"]);
    this.tabs.addPermanent("program", "Program", programPage);
    this.tabs.addPermanent("tones", "Tones", tonesPage);
    this.tabs.addPermanent("shapes", "Shapes", shapesPage);
    this.tabs.setCurrent("program");
    // The strip: what the editor says, and its commands.
    this.strip.trailing.append(this.revert.root, this.safe.root, this.trigger.root, this.triggerBoth.root, this.write.root);
    this.root.append(header, this.tabs.root, this.strip.root);
    ctx.transport.send({ action: `${device}__editor_open` }, "Opening the Addressing Editor…");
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
    return this.ctx.transport.send({ action: `${this.device}__editor_${name}`, ...params }, feedback);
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

  /** The program's rows: each top-level item, a block's gates under it unless it is folded. */
  private entries(output: Output | undefined): Entry[] {
    const rows: Entry[] = [];
    (output?.program ?? []).forEach((item, at) => {
      rows.push({ key: pathKey([at]), path: [at], item, child: false });
      if (isBlock(item) && !this.collapsed.has(pathKey([at]))) item.items.forEach((gate, inner) => rows.push({ key: pathKey([at, inner]), path: [at, inner], item: gate, child: true }));
    });
    return rows;
  }

  /** The gates by the tones' names, in a check combo; a block's row its fold, its count and its gates instead. */
  private tonesCell(entry: Entry, cell: HTMLElement, fresh: boolean): void {
    const block = isBlock(entry.item);
    if (fresh || cell.dataset.kind !== (block ? "block" : "gate")) {
      cell.dataset.kind = block ? "block" : "gate";
      cell.replaceChildren();
      if (block) {
        const fold = element("button", "quiet glyph square disclosure");
        fold.type = "button";
        fold.addEventListener("click", () => { const key = this.blockKey(cell); if (this.collapsed.has(key)) this.collapsed.delete(key); else this.collapsed.add(key); this.show(); });
        const count = new NumberBox("Repeat", true, () => [1, null], () => 1, value => this.editBlock(this.blockKey(cell), block => { block.repeat = value; }));
        count.spin.root.classList.add("addr-repeat");
        (cell as HTMLElement & { count?: NumberBox }).count = count;
        cell.append(fold, element("span", "row-label", "Repeat ×"), count.spin.root, element("span", "note addr-block-note"));
      } else {
        const combo = new CheckCombo("no tones");
        combo.edited = values => this.editGate(this.entryOf(cell), gate => { gate.tones = values.map(Number); });
        (cell as HTMLElement & { combo?: CheckCombo }).combo = combo;
        cell.append(combo.root);
      }
    }
    cell.dataset.path = entry.key;
    const tones = this.tonesOf(this.output());
    if (isBlock(entry.item)) {
      const folded = this.collapsed.has(entry.key);
      const fold = cell.querySelector<HTMLButtonElement>(".disclosure")!;
      fold.classList.toggle("open", !folded);
      fold.title = folded ? "Show this block's gates" : "Fold this block's gates";
      (cell as HTMLElement & { count?: NumberBox }).count!.show(entry.item.repeat);
      setText(cell.querySelector(".addr-block-note")!, `${entry.item.items.length} gate${entry.item.items.length === 1 ? "" : "s"}`);
    } else {
      const combo = (cell as HTMLElement & { combo?: CheckCombo }).combo!;
      combo.set(tones.map(tone => ({ value: String(tone.index), label: toneName(tone) })), entry.item.tones.map(String));
      combo.disabled = !this.state?.open;
    }
  }

  private shapeCell(entry: Entry, cell: HTMLElement, fresh: boolean): void {
    if (isBlock(entry.item)) { if (cell.dataset.kind !== "block") { cell.dataset.kind = "block"; cell.replaceChildren(); } return; }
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

  private previousCell(entry: Entry, cell: HTMLElement, fresh: boolean): void {
    if (isBlock(entry.item)) { if (cell.dataset.kind !== "block") { cell.dataset.kind = "block"; cell.replaceChildren(); } return; }
    if (fresh || cell.dataset.kind !== "gate") {
      cell.dataset.kind = "gate";
      const toggle = switchButton(on => this.editGate(this.entryOf(cell), gate => { gate.with_previous = on; }));
      toggle.title = "Start with the row before (its gap is not used)";
      cell.replaceChildren(toggle);
    }
    cell.dataset.path = entry.key;
    const toggle = cell.querySelector<HTMLButtonElement>(".switch")!;
    setChecked(toggle, entry.item.with_previous);
    toggle.disabled = !this.state?.open;
  }

  private entryOf(cell: HTMLElement): Entry | undefined { return this.entries(this.output()).find(entry => entry.key === cell.dataset.path); }
  private blockKey(cell: HTMLElement): string { return cell.dataset.path ?? ""; }

  // ------------------------------------------------------------- intents
  private chooseOutput(awg: number): void { this.awg = awg; this.gate = this.tone = null; this.show(); }

  /** The whole program sent again with one change (the device takes the program whole). */
  private setProgram(change: (items: Item[]) => void, pick?: number[]): void {
    const output = this.output();
    if (!output) return;
    const items = clone(output.program);
    change(items);
    if (pick) this.gate = pathKey(pick);
    // The device takes the program as JSON text (its command schema has no free-form array).
    this.send("set_program", { awg: output.awg, items: JSON.stringify(items) });
  }

  private editGate(entry: Entry | undefined, change: (gate: Gate) => void): void {
    if (!entry || isBlock(entry.item)) return;
    this.setProgram(items => {
      const [at, inner] = entry.path;
      const holder = items[at!]!;
      const gate = inner === undefined ? holder as Gate : (holder as Block).items[inner]!;
      change(gate);
    });
  }

  private editBlock(key: string, change: (block: Block) => void): void {
    const at = Number(key.split(".")[0]);
    this.setProgram(items => { const block = items[at]; if (block && isBlock(block)) change(block); });
  }

  private picked(): Entry | undefined { return this.entries(this.output()).find(entry => entry.key === this.gate); }

  /** A new gate after the picked row (inside its block when it is a block's gate), else at the end. */
  private addAfter(): void {
    const shape = this.shapes()[0]?.name ?? "";
    const gate: Gate = { tones: [], shape, scale: 0, phase: 0, gap_ns: 0, with_previous: false };
    const entry = this.picked();
    this.setProgram(items => {
      if (entry?.child) { (items[entry.path[0]!] as Block).items.splice(entry.path[1]! + 1, 0, gate); this.gate = pathKey([entry.path[0]!, entry.path[1]! + 1]); }
      else { const at = entry ? entry.path[0]! + 1 : items.length; items.splice(at, 0, gate); this.gate = pathKey([at]); }
    });
  }

  /** A top-level gate becomes a block repeating it (twice); a block gives its gates back to the program. */
  private groupOrUngroup(): void {
    const entry = this.picked();
    if (!entry || entry.child) return;
    const at = entry.path[0]!;
    this.setProgram(items => {
      const item = items[at]!;
      if (isBlock(item)) items.splice(at, 1, ...item.items);
      else items.splice(at, 1, { repeat: 2, items: [item] });
    }, [at]);
  }

  private move(step: number): void {
    const entry = this.picked();
    if (!entry) return;
    this.setProgram(items => {
      const list: Item[] = entry.child ? (items[entry.path[0]!] as Block).items : items;
      const at = entry.path[entry.path.length - 1]!, to = at + step;
      if (to < 0 || to >= list.length) return;
      [list[at], list[to]] = [list[to]!, list[at]!];
      this.gate = pathKey(entry.child ? [entry.path[0]!, to] : [to]);
    });
  }

  private copy(): void {
    const entry = this.picked();
    if (!entry) return;
    this.setProgram(items => {
      const list: Item[] = entry.child ? (items[entry.path[0]!] as Block).items : items;
      const at = entry.path[entry.path.length - 1]!;
      list.splice(at + 1, 0, clone(list[at]!));
      this.gate = pathKey(entry.child ? [entry.path[0]!, at + 1] : [at + 1]);
    });
  }

  private removeEntry(): void {
    const entry = this.picked();
    if (!entry) return;
    this.setProgram(items => {
      const list: Item[] = entry.child ? (items[entry.path[0]!] as Block).items : items;
      list.splice(entry.path[entry.path.length - 1]!, 1);
      this.gate = null;
    });
  }

  private newTone(): void {
    const tones = this.tonesOf(this.output());
    const index = tones.length ? Math.max(...tones.map(tone => tone.index)) + 1 : 0;
    this.tone = String(index);
    // A new tone is silent: no frequency, idle 0 (dark), no phase, no label.
    this.setTone({ index, frequency_hz: 0, idle: 0, phase: 0, label: "", note: null }, {});
  }

  private toneNumber(tone: Tone, field: "idle" | "phase", text: string): void {
    const value = this.number(text, true);
    if (value !== null) this.setTone(tone, { [field]: value });
  }

  /** A tone is sent whole (SPEC §7.1): its row as the state holds it, one column changed. */
  private setTone(tone: Tone, change: Partial<Pick<Tone, "frequency_hz" | "idle" | "phase" | "label">>): void {
    const { index, frequency_hz, idle, phase, label } = { ...tone, ...change };
    this.send("set_tones", { awg: this.awg, tones: [{ index, frequency_hz, idle, phase, label }] });
  }

  private async rename(): Promise<void> {
    if (this.shape === null) return;
    const name = await prompt("Rename shape", "Name", this.shape);
    if (name && name.trim() && name.trim() !== this.shape) this.send("rename_shape", { name: this.shape, new_name: name.trim() }, "Renaming the shape…");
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
    const over = (item: Output): boolean => item.compiled.peak_sum > item.amplitude_limit;
    // Header: where the output stands, and the card.
    if (output) {
      // Once started an output plays its sequence once, or repeats it until All off (its repeat).
      const once = output.repeat === "once";
      const stands = !live ? "card not open" : output.safe || state.safe ? "all off"
        : output.playing ? (once ? "started (plays its sequence once)" : "playing (repeats until All off)")
        : output.armed ? `armed, waiting for ${output.trigger_input}; then ${once ? "plays once" : "repeats until All off"}` : "not armed";
      const gates = this.entries(output).filter(entry => !isBlock(entry.item)).length;
      setElided(this.headline, `${this.tonesOf(output).length} tones · ${gates} gate${gates === 1 ? "" : "s"} · ${stands}${state.dirty ? " · the draft differs from the card" : ""}`);
      setState(this.dot, !live || state.error ? "error" : output.safe || state.safe ? "warning" : output.playing || output.armed ? "running" : "idle");
      this.dot.title = stands;
    }
    this.showBoard(state);
    // Program: its rows, its timing and what it compiles to, the lanes.
    this.timeUnits.value = this.timeUnitName;
    this.program.titles({ gap: `Gap (${this.timeUnitName})` });
    const entries = this.entries(output);
    if (this.gate !== null && !entries.some(entry => entry.key === this.gate)) this.gate = null;
    this.program.setRows(entries, this.gate);
    this.program.disabled = !live;
    const entry = this.picked();
    this.group.text = entry && isBlock(entry.item) ? "Ungroup" : "Repeat";
    this.group.title = entry && isBlock(entry.item) ? "Give this block's gates back to the program" : "Repeat this gate as a block (one level: a block holds gates)";
    this.addGate.disabled = !live || !output;
    this.group.disabled = !live || !entry || entry.child;
    for (const button of [this.up, this.down, this.duplicate, this.remove]) button.disabled = !live || !entry;
    this.fileButton.disabled = !live || !output;
    if (output) this.repeatChoice.setCurrent(output.repeat);
    this.repeatChoice.disabled = !live || !output;
    this.repeatChoice.root.title = "Once: the sequence plays once per start. Forever: it repeats until All off. Write to card applies it";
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
    this.removeTone.disabled = !live || this.tone === null;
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
    this.removeShape.disabled = !live || !chosen || uses.length > 0;
    this.removeShape.title = uses.length ? `Used by ${uses.join(", ")}: remove those gates' use of it first` : "Remove this shape from the library";
    this.showShape(chosen);
    // The strip's commands: Write is held while an output does not compile, or its peak sum is over the limit.
    const held = outputs.filter(item => !item.compiled.ok || over(item));
    const writable = state.write_enabled;
    this.write.disabled = !writable;
    this.write.setDirty(writable && state.dirty);
    this.write.title = !live ? "The card is not open" : held.length
      ? held.map(item => `${item.label}: ${item.compiled.issues[0] ?? `peak amplitude sum ${item.compiled.peak_sum} is over ${item.amplitude_limit}`}`).join("\n")
      : "Write both outputs' programs to the card and wait for the trigger; this becomes the device's saved configuration";
    this.revert.disabled = !live || !state.dirty;
    this.safe.disabled = !live;
    // Trigger once plays what the output holds armed (SPEC §7.10); an output not armed has nothing to play.
    this.trigger.disabled = !live || !output?.armed;
    this.trigger.title = output && !output.armed ? `${output.label} is not armed: Write to card arms it`
      : `Start ${output?.label ?? "the output"}'s sequence from the computer (a test; the experiment triggers it by hardware); it repeats until All off`;
    // Trigger both starts both outputs at once, as the both-outputs trigger input does; something must be armed.
    const armed = outputs.filter(item => item.armed);
    this.triggerBoth.disabled = !live || !armed.length;
    this.triggerBoth.title = !armed.length ? "No output is armed: Write to card arms them"
      : "Start both outputs' sequences at once from the computer, as DIO6 does (a test); each repeats until All off";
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
          key: pathKey(span.item_path), start: span.start_ns * 1e-9, end: span.end_ns * 1e-9, samples: shapes.get(span.shape)?.samples_amplitude ?? [1],
          height: Math.abs(span.scale) / top,
          tip: `#${pathWords(span.item_path)} · ${span.shape} · scale ${span.scale} · phase ${span.phase} · ${timeText(span.start_ns * 1e-9)} to ${timeText(span.end_ns * 1e-9)}`,
        })),
      };
    });
    this.lanes.set(lanes, end * 1e-9, this.gate);
  }

  /** The picked shape: its amplitude samples, and its phase codes when it has them, over its own duration. */
  private showShape(shape: Shape | undefined): void {
    this.shapeBox.title = shape ? shape.name : "Shape";
    setElided(this.shapeSummary, shape ? `${shape.samples_amplitude.length} samples × ${timeText(shape.sample_ns * 1e-9)}${shape.source ? ` · from ${shape.source}` : ""}` : "No shape yet: Import shape…");
    if (!shape) { this.shapeView.set([], 1, null); return; }
    const span = shape.duration_ns * 1e-9;
    const phases = shape.samples_phase;
    const reach = phases?.length ? Math.max(1, ...phases.map(Math.abs)) : 1;
    this.shapeView.set([
      { key: "amplitude", label: "Amplitude (0 to 1)", items: [{ key: "amplitude", start: 0, end: span, samples: shape.samples_amplitude, height: 1, tip: `${shape.samples_amplitude.length} samples` }] },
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
