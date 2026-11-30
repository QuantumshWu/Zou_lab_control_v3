// "<role> Addressing Editor" (an addressing card's Control): the header chooses
// the output (AWG0, AWG1) and says how the card stands (its Board popup: the
// card, its clock, its tone mode, its temperature, what is still to confirm on
// hardware); the Program page is the output's gate program -- a table of gates
// (tones, shape, scale, phase, gap, with previous) and one level of repeat
// blocks, its timing and what it compiles to (duration, segments, resolution,
// peak amplitude sum, issues), and every tone's lane on one time axis with the
// gates drawn as their shapes; the Tones page is the tone table; the Shapes
// page the shape library.  The strip under them says the editor's status, with
// Revert, All off, Stop, Trigger once and Write to card.  The configuration, its
// compilation, its rules and the card are the device's (its editor_* commands,
// its `addressing_editor` notice); this page draws what the notice states and
// sends what the operator does -- it compiles and checks nothing.
import { CheckCombo, ComboBox, GroupBox, LaneView, Menu, PathEdit, Popup, Readout, Segmented, StatusStrip, TabWidget, command, element, form, frame, prompt, row, ruledList, setElided, setState, setText, setTitle, spinBox, statusDot, summary, switchButton, setChecked, timeText, } from "../fluent/index.js";
import { queueStatus } from "../shell.js";
const isBlock = (item) => "repeat" in item;
const clone = (value) => JSON.parse(JSON.stringify(value));
/** The units a column of numbers is read in: what one of each is in its base unit. A displayed number converts; a typed one keeps its digits. */
const FREQUENCY_UNITS = [["Hz", 1], ["kHz", 1e3], ["MHz", 1e6]];
const TIME_UNITS = [["ns", 1], ["µs", 1e3], ["ms", 1e6]];
const scaleOf = (units, unit) => units.find(([name]) => name === unit)?.[1] ?? 1;
/** A whole number of base units in `scale`, every digit it has. */
const inUnit = (value, scale) => String(Number((value / scale).toFixed(Math.max(0, Math.round(Math.log10(scale))))));
const code = (value) => String(Math.round(value));
const cardId = (id) => id === null ? "—" : typeof id === "number" ? `0x${id.toString(16).toUpperCase()}` : id;
const toneName = (tone) => tone.label ? `${tone.index} · ${tone.label}` : String(tone.index);
/** One segment tick (SPEC §1: `awg_sequency_time_set` × 4 ns), until the catalogue says it. */
const TICK_NS = 4;
/** A number box that commits what is typed on Enter or on leaving it, and a step at once; the owner's value is
 * written into it only while it is not being typed into. */
class NumberBox {
    integer;
    spin;
    constructor(label, integer, bounds, step, commit = () => { }) {
        this.integer = integer;
        this.spin = spinBox({ step, bounds, decimal: !integer, label, commit });
        const input = this.spin.input;
        input.addEventListener("change", () => { const value = this.value; if (value !== null)
            commit(value); });
        input.addEventListener("keydown", event => { if (event.key === "Enter")
            input.blur(); });
    }
    get value() {
        const text = this.spin.text.trim();
        const value = text === "" ? NaN : Number(text);
        return Number.isFinite(value) ? (this.integer ? Math.round(value) : value) : null;
    }
    show(value) {
        if (document.activeElement === this.spin.input)
            return;
        const text = String(value);
        if (this.spin.text !== text) {
            this.spin.input.value = text;
            this.spin.refresh();
        }
    }
    set disabled(disabled) { if (this.spin.input.disabled !== disabled) {
        this.spin.input.disabled = disabled;
        this.spin.refresh();
    } }
}
/** FluentTableView: a header row that stays at the top, a hairline under each row, numbers set right in tabular
 * digits.  A click picks a row; a click on the picked row's typed cell, a double click, Enter or typing types into
 * it -- Enter or leaving commits, Escape cancels, Tab moves to the next typed cell; up and down pick the next row.
 * `classes` marks a row (muted, a block's, a child's). */
class Table {
    columns;
    keyOf;
    classes;
    root = element("div", "addr-table card bordered");
    head = element("div", "addr-table-row head");
    rows = new Map();
    order = [];
    picked = null;
    editing = null;
    live = true;
    chosen = () => { };
    constructor(columns, keyOf, template, classes = () => ({})) {
        this.columns = columns;
        this.keyOf = keyOf;
        this.classes = classes;
        this.root.tabIndex = 0;
        this.root.style.gridTemplateColumns = template;
        this.root.append(this.head);
        this.root.addEventListener("keydown", event => this.key(event));
        this.titles();
    }
    /** Column words again (a unit changed). */
    titles(words = {}) {
        for (const column of this.columns)
            if (words[column.key])
                column.title = words[column.key];
        this.head.replaceChildren(...this.columns.map(column => element("span", `addr-cell${column.left ? " left" : ""}`, column.title)));
        for (const entry of this.rows.values())
            this.fill(entry, false);
    }
    set disabled(disabled) {
        this.live = !disabled;
        this.root.classList.toggle("disabled", disabled);
        if (disabled)
            this.editing?.input.blur();
    }
    get current() { return this.picked; }
    setRows(rows, picked) {
        const order = rows.map(this.keyOf);
        for (const key of [...this.rows.keys()])
            if (!order.includes(key)) {
                this.rows.get(key).node.remove();
                this.rows.delete(key);
            }
        for (const item of rows) {
            const key = this.keyOf(item);
            let entry = this.rows.get(key);
            const fresh = !entry;
            if (!entry) {
                entry = this.make(key, item);
                this.rows.set(key, entry);
            }
            entry.row = item;
            this.fill(entry, fresh);
        }
        if (order.join("\u0001") !== this.order.join("\u0001")) {
            this.order = order;
            this.root.replaceChildren(this.head, ...order.map(key => this.rows.get(key).node));
        }
        this.pick(picked && order.includes(picked) ? picked : null, false);
    }
    pick(key, reveal = true) {
        this.picked = key;
        for (const [at, entry] of this.rows)
            entry.node.classList.toggle("selected", at === key);
        if (reveal && key !== null)
            this.rows.get(key)?.node.scrollIntoView({ block: "nearest" });
    }
    make(key, item) {
        const node = element("div", "addr-table-row");
        const cells = new Map();
        for (const column of this.columns) {
            const cell = element("span", `addr-cell${column.left ? " left" : ""}${column.control ? " control" : ""}`);
            cell.dataset.column = column.key;
            cells.set(column.key, cell);
            node.append(cell);
        }
        node.addEventListener("pointerdown", event => {
            if (event.button !== 0 || event.target.closest("input, button, select"))
                return;
            const column = event.target.closest("[data-column]")?.dataset.column;
            const again = this.picked === key;
            this.root.focus({ preventScroll: true });
            if (!again) {
                this.pick(key, false);
                this.chosen(key);
                return;
            }
            if (column)
                setTimeout(() => this.edit(key, column, null));
        });
        node.addEventListener("dblclick", event => {
            const column = event.target.closest("[data-column]")?.dataset.column;
            if (column)
                this.edit(key, column, null);
        });
        return { node, cells, row: item };
    }
    fill(entry, fresh) {
        for (const [name, on] of Object.entries(this.classes(entry.row)))
            entry.node.classList.toggle(name, on);
        for (const column of this.columns) {
            const cell = entry.cells.get(column.key);
            if (column.tip)
                setTitle(cell, column.tip(entry.row));
            if (column.control) {
                column.control(entry.row, cell, fresh);
                continue;
            }
            if (this.editing?.key === this.keyOf(entry.row) && this.editing.column === column.key)
                continue;
            setText(cell, column.text?.(entry.row) ?? "");
        }
    }
    typed(column, row) { return Boolean(column.commit && column.text && !column.control && (column.editable?.(row) ?? true)); }
    /** One cell typed into, over the cell's whole box. */
    edit(key, name, typed) {
        const entry = this.rows.get(key), column = this.columns.find(item => item.key === name), cell = entry?.cells.get(name);
        if (!entry || !column || !cell || !this.live || !this.typed(column, entry.row))
            return;
        this.editing?.input.blur();
        if (this.picked !== key) {
            this.pick(key);
            this.chosen(key);
        }
        const draft = (row) => column.draft?.(row) ?? column.text(row);
        const input = element("input");
        input.type = "text";
        input.spellcheck = false;
        input.value = typed ?? draft(entry.row);
        cell.replaceChildren(input);
        this.editing = { key, column: name, input };
        let done = false;
        const finish = (keep, next) => {
            if (done)
                return;
            done = true;
            this.editing = null;
            const text = input.value.trim(), row = this.rows.get(key)?.row ?? entry.row;
            cell.textContent = column.text(row);
            if (keep && text !== draft(row))
                column.commit(row, text);
            this.root.focus({ preventScroll: true });
            if (next)
                setTimeout(() => this.edit(key, next, null));
        };
        input.addEventListener("keydown", event => {
            event.stopPropagation();
            if (event.key === "Enter") {
                event.preventDefault();
                finish(true, null);
            }
            else if (event.key === "Escape") {
                event.preventDefault();
                finish(false, null);
            }
            else if (event.key === "Tab") {
                event.preventDefault();
                const typed = this.columns.filter(item => this.typed(item, entry.row)).map(item => item.key);
                finish(true, typed[(typed.indexOf(name) + (event.shiftKey ? -1 : 1) + typed.length) % typed.length] ?? null);
            }
        });
        input.addEventListener("blur", () => finish(true, null));
        input.focus();
        if (typed === null)
            input.select();
    }
    key(event) {
        if (this.editing || this.picked === null || event.target.closest("input, button, select"))
            return;
        const at = this.order.indexOf(this.picked);
        const first = this.columns.find(column => this.typed(column, this.rows.get(this.picked).row))?.key;
        if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            const next = this.order[Math.min(this.order.length - 1, Math.max(0, at + (event.key === "ArrowDown" ? 1 : -1)))];
            if (next !== undefined && next !== this.picked) {
                this.pick(next);
                this.chosen(next);
            }
        }
        else if ((event.key === "Enter" || event.key === "F2") && first) {
            event.preventDefault();
            this.edit(this.picked, first, null);
        }
        else if (/^[0-9.\-]$/.test(event.key) && !event.ctrlKey && !event.altKey && first) {
            event.preventDefault();
            this.edit(this.picked, first, event.key);
        }
    }
}
const pathKey = (path) => path.join(".");
const pathWords = (path) => path.map(at => at + 1).join(".");
// ------------------------------------------------------------------ the window
class AddressingEditorWindow {
    ctx;
    device;
    key = "addressing-editor";
    title = "Addressing Editor";
    windowTitle;
    root = element("div", "window addressing-editor");
    state = null;
    catalog = {};
    named = "";
    /** A refusal of this window's own command, the newest word until the editor speaks again (as the SLM Editor's). */
    refusal = "";
    awg = 0;
    frequencyUnit = "MHz";
    timeUnitName = "µs";
    gate = null;
    tone = null;
    shape = null;
    collapsed = new Set();
    // header
    dot = statusDot();
    outputs = new Segmented(value => this.chooseOutput(Number(value)));
    headline = summary();
    boardButton = command("Card", () => this.boardPopup.toggle(), { title: "The card: its bus, clock, tone mode, temperature and what is to confirm on hardware" });
    boardPopup;
    boardValues = new Map();
    checks = ruledList("addr-checks");
    checksTitle = element("div", "section-title");
    tabs = new TabWidget();
    // Program
    program;
    addGate = command("Add gate", () => this.addAfter());
    group = command("Repeat", () => this.groupOrUngroup(), { words: ["Repeat", "Ungroup"] });
    up = command("Move up", () => this.move(-1));
    down = command("Move down", () => this.move(1));
    duplicate = command("Duplicate", () => this.copy());
    remove = command("Remove", () => this.removeEntry(), { role: "destructive" });
    timeUnits = new ComboBox(value => { this.timeUnitName = String(value); this.show(); });
    /** The vendor's CSV table in and out, in one menu (as the Devices window's New… lists its templates). */
    fileButton = command("File…", () => this.fileMenu(), { title: "The vendor software's CSV table: import one into this output, or export this output for it" });
    csvPopup;
    csvPath = new PathEdit(() => { }, () => void this.browse(this.csvPath, "import_csv", "Vendor CSV table", "Vendor CSV tables (*.csv)"));
    csvSegment;
    ticks;
    tickTime = new Readout("", true);
    facts = new Map();
    peakLabel = element("span", "row-label", "Peak sum");
    issues = element("div", "addr-issues");
    lanes = new LaneView();
    // Tones
    toneTable;
    frequencyUnits = new ComboBox(value => { this.frequencyUnit = String(value); this.show(); });
    addTone = command("Add tone", () => this.newTone());
    removeTone = command("Remove tone", () => { if (this.tone !== null)
        this.send("set_tones", { awg: this.awg, tones: [{ index: Number(this.tone), remove: true }] }); }, { role: "destructive" });
    fillButton = command("Fill frequencies…", () => this.fillPopup.toggle(), { title: "Give a run of tones frequencies a spacing apart" });
    fillPopup;
    fillLabels = [];
    fillStart;
    fillSpacing;
    fillFirst;
    fillCount;
    // Shapes
    shapeTable;
    importShapeButton = command("Import shape…", () => this.shapePopup.toggle(), { title: "Read a shape from a text file: one sample a line, its amplitude (0 to 1) and optionally its phase code" });
    renameShape = command("Rename…", () => void this.rename());
    removeShape = command("Remove", () => { if (this.shape !== null)
        this.send("remove_shape", { name: this.shape }, "Removing the shape…"); }, { role: "destructive" });
    shapePopup;
    shapePath = new PathEdit(() => { }, () => void this.browse(this.shapePath, "import_shape", "Shape", "Shapes (*.txt *.csv);;All files (*.*)"));
    shapeSample;
    shapeName = element("input");
    shapeView = new LaneView({ fill: true });
    shapeBox = new GroupBox("Shape");
    shapeSummary = summary();
    // the strip
    strip = new StatusStrip();
    revert = command("Revert", () => this.send("revert", {}, "Reverting to the saved configuration…"), { title: "Put the draft back to the configuration last written to the card" });
    safe = command("All off", () => this.send("safe", {}, "Switching every tone off…"), { role: "destructive", title: "Set every tone's amplitude of both outputs to zero and stop their sequences; Write to card brings them back" });
    stop = command("Stop", () => this.send("stop", { awg: this.awg }, "Stopping the sequence…"), { role: "destructive" });
    trigger = command("Trigger once", () => this.send("trigger_once", { awg: this.awg }, "Triggering once…"));
    write = command("Write to card", () => this.send("write", {}, "Writing to the card…"), { role: "primary" });
    constructor(ctx, device) {
        this.ctx = ctx;
        this.device = device;
        this.windowTitle = `${device} Addressing Editor`;
        // Header: the output chosen, where it stands, the card.
        const header = element("header", "card header");
        const identity = element("div", "identity");
        identity.append(this.dot, element("span", "name", "Output"));
        header.append(identity, this.outputs.root, this.headline, this.boardButton.root);
        this.boardPopup = new Popup(this.boardButton, this.boardForm(), ["--addr-board-min-w", "--addr-board-min-h"]);
        // Program
        this.program = new Table([
            { key: "at", title: "#", text: entry => pathWords(entry.path) },
            { key: "tones", title: "Tones", left: true, control: (entry, cell, fresh) => this.tonesCell(entry, cell, fresh) },
            { key: "shape", title: "Shape", left: true, control: (entry, cell, fresh) => this.shapeCell(entry, cell, fresh) },
            { key: "scale", editable: entry => !isBlock(entry.item), title: "Scale (code)", text: entry => isBlock(entry.item) ? "" : code(entry.item.scale),
                commit: (entry, text) => this.editGate(entry, gate => { gate.scale = this.number(text, true) ?? gate.scale; }) },
            { key: "phase", editable: entry => !isBlock(entry.item), title: "Phase (code)", text: entry => isBlock(entry.item) ? "" : code(entry.item.phase),
                commit: (entry, text) => this.editGate(entry, gate => { gate.phase = this.number(text, true) ?? gate.phase; }) },
            { key: "gap", editable: entry => !isBlock(entry.item), title: "Gap (µs)", text: entry => isBlock(entry.item) ? "" : inUnit(entry.item.gap_ns, this.timeScale()),
                commit: (entry, text) => this.editGate(entry, gate => { const value = this.number(text, false); if (value !== null)
                    gate.gap_ns = Math.round(value * this.timeScale()); }) },
            { key: "previous", title: "With previous", left: true, control: (entry, cell, fresh) => this.previousCell(entry, cell, fresh) },
        ], entry => entry.key, "max-content minmax(max-content, 2fr) minmax(max-content, 1fr) repeat(3, max-content) minmax(max-content, 1fr)", entry => ({ block: isBlock(entry.item), child: entry.child, previous: !isBlock(entry.item) && entry.item.with_previous }));
        this.program.chosen = key => { this.gate = key; this.lanes.reveal(key); this.show(); };
        this.program.root.classList.add("addr-program");
        const programPage = element("div", "addr-page");
        const edits = element("div", "addr-toolbar");
        this.timeUnits.root.classList.add("unit-picker");
        this.timeUnits.setChoices(TIME_UNITS.map(([unit]) => [unit, unit]));
        this.timeUnits.value = this.timeUnitName;
        edits.append(this.addGate.root, this.group.root, this.up.root, this.down.root, this.duplicate.root, this.remove.root, element("span", "spacer"), element("span", "row-label", "Time in"), this.timeUnits.root, this.fileButton.root);
        this.csvSegment = new NumberBox("Segment length (ns)", true, () => [1, null], () => TICK_NS);
        this.csvSegment.show(TICK_NS * 62);
        const csv = form("addr-popup-form");
        const csvActions = element("div", "form-actions");
        csvActions.append(command("Import", () => {
            const [path, segment_ns] = [this.csvPath.value.trim(), this.csvSegment.value];
            if (!path || segment_ns === null)
                return;
            this.csvPopup.close();
            this.send("import_csv", { awg: this.awg, path, segment_ns }, "Importing the vendor table…");
        }, { role: "primary" }).root);
        csv.append(row("File", this.csvPath.root), row("Segment length (ns)", this.csvSegment.spin.root), csvActions);
        this.csvPopup = new Popup(this.fileButton, csv, ["--addr-popup-min-w", "--addr-popup-min-h"]);
        // What the program compiles to, and its one setting: the segment length.
        const timing = element("div", "addr-toolbar addr-summary");
        this.ticks = new NumberBox("Segment length", true, () => [1, null], () => 1, value => {
            if (value !== this.output()?.segment_ticks)
                this.send("set_timing", { awg: this.awg, segment_ticks: value }, "Setting the segment length…");
        });
        this.ticks.spin.root.title = "Each segment's length, in ticks of the card's sequence clock";
        timing.append(element("span", "row-label", "Segment length (ticks)"), this.ticks.spin.root, this.tickTime.root);
        for (const [key, words] of [["duration", "Duration"], ["segments", "Segments"], ["resolution", "Resolution"], ["peak", ""]]) {
            const value = new Readout("", true);
            this.facts.set(key, value);
            timing.append(key === "peak" ? this.peakLabel : element("span", "row-label", words), value.root);
        }
        const lanesCard = frame(true, "addr-lanes-card");
        lanesCard.append(this.lanes.root);
        this.lanes.picked = key => { this.gate = key; this.program.pick(key); this.show(); };
        programPage.append(edits, this.program.root, timing, this.issues, lanesCard);
        // Tones
        this.toneTable = new Table([
            { key: "index", title: "Tone", text: tone => String(tone.index) },
            { key: "label", title: "Label", left: true, text: tone => tone.label ?? "", commit: (tone, text) => this.send("set_tones", { awg: this.awg, tones: [{ index: tone.index, label: text }] }) },
            { key: "frequency", title: "Frequency (MHz)", text: tone => inUnit(tone.frequency_hz, this.frequencyScale()), commit: (tone, text) => {
                    const value = this.number(text, false);
                    if (value !== null)
                        this.send("set_tones", { awg: this.awg, tones: [{ index: tone.index, frequency_hz: Math.round(value * this.frequencyScale()) }] });
                } },
            { key: "amplitude", title: "Initial amplitude (code)", text: tone => code(tone.amplitude), commit: (tone, text) => this.toneNumber(tone, "amplitude", text) },
            { key: "phase", title: "Initial phase (code)", text: tone => code(tone.phase), commit: (tone, text) => this.toneNumber(tone, "phase", text) },
            { key: "note", title: "Note", left: true, text: tone => tone.note ?? "", tip: tone => tone.note ?? "" },
        ], tone => String(tone.index), "repeat(5, max-content) minmax(max-content, 1fr)", tone => ({ noted: Boolean(tone.note) }));
        this.toneTable.chosen = key => { this.tone = key; this.show(); };
        const tonesPage = element("div", "addr-page");
        const toneBar = element("div", "addr-toolbar");
        this.frequencyUnits.root.classList.add("unit-picker");
        this.frequencyUnits.setChoices(FREQUENCY_UNITS.map(([unit]) => [unit, unit]));
        this.frequencyUnits.value = this.frequencyUnit;
        toneBar.append(this.addTone.root, this.removeTone.root, this.fillButton.root, element("span", "spacer"), element("span", "row-label", "Frequency in"), this.frequencyUnits.root);
        tonesPage.append(toneBar, this.toneTable.root);
        this.fillStart = new NumberBox("Start", false, () => [0, null], () => 1);
        this.fillSpacing = new NumberBox("Spacing", false, () => [null, null], () => 0.1);
        this.fillFirst = new NumberBox("First tone", true, () => [0, (this.state?.limits.channels ?? 128) - 1], () => 1);
        this.fillCount = new NumberBox("Tones", true, () => [1, this.state?.limits.channels ?? 128], () => 1);
        this.fillStart.show(100);
        this.fillSpacing.show(1);
        this.fillFirst.show(0);
        this.fillCount.show(1);
        const fill = form("addr-popup-form");
        const startRow = row("Start", this.fillStart.spin.root), spacingRow = row("Spacing", this.fillSpacing.spin.root);
        this.fillLabels = [startRow.querySelector(".field-label"), spacingRow.querySelector(".field-label")];
        const fillActions = element("div", "form-actions");
        fillActions.append(command("Fill", () => {
            const [start, spacing, first, count] = [this.fillStart.value, this.fillSpacing.value, this.fillFirst.value, this.fillCount.value];
            if (start === null || spacing === null || first === null || count === null)
                return;
            this.fillPopup.close();
            const scale = this.frequencyScale();
            this.send("fill_frequencies", { awg: this.awg, start_hz: Math.round(start * scale), spacing_hz: Math.round(spacing * scale), first, count }, "Filling the frequencies…");
        }, { role: "primary" }).root);
        fill.append(startRow, spacingRow, row("First tone", this.fillFirst.spin.root), row("Tones", this.fillCount.spin.root), fillActions);
        this.fillPopup = new Popup(this.fillButton, fill, ["--addr-popup-min-w", "--addr-popup-min-h"]);
        // Shapes
        this.shapeTable = new Table([
            { key: "name", title: "Name", left: true, text: shape => shape.name },
            { key: "source", title: "Source", left: true, text: shape => shape.source || "—", tip: shape => shape.source },
            { key: "samples", title: "Samples", text: shape => String(shape.samples_amplitude.length) },
            { key: "sample", title: "Sample length", text: shape => timeText(shape.sample_ns * 1e-9) },
            { key: "duration", title: "Duration", text: shape => timeText(shape.duration_ns * 1e-9) },
            { key: "used", title: "Used by", left: true, text: shape => shape.used_by.join(", ") || "—", tip: shape => shape.used_by.join("\n") },
        ], shape => shape.name, "minmax(max-content, 1fr) minmax(0, 1fr) repeat(3, max-content) minmax(max-content, 1fr)");
        this.shapeTable.chosen = key => { this.shape = key; this.show(); };
        const shapesPage = element("div", "addr-page");
        const shapeBar = element("div", "addr-toolbar");
        shapeBar.append(this.importShapeButton.root, this.renameShape.root, this.removeShape.root);
        this.shapeBox.root.classList.add("addr-shape");
        this.shapeBox.header.append(this.shapeSummary);
        this.shapeBox.body.append(this.shapeView.root);
        shapesPage.append(shapeBar, this.shapeTable.root, this.shapeBox.root);
        this.shapeSample = new NumberBox("Sample length (ns)", true, () => [1, null], () => TICK_NS);
        this.shapeSample.show(TICK_NS * 62);
        this.shapeName.type = "text";
        this.shapeName.spellcheck = false;
        this.shapeName.placeholder = "the file's name";
        const shape = form("addr-popup-form");
        const shapeActions = element("div", "form-actions");
        shapeActions.append(command("Import", () => {
            const [path, sample_ns] = [this.shapePath.value.trim(), this.shapeSample.value];
            if (!path || sample_ns === null)
                return;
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
        this.strip.trailing.append(this.revert.root, this.safe.root, this.stop.root, this.trigger.root, this.write.root);
        this.root.append(header, this.tabs.root, this.strip.root);
        ctx.transport.send({ action: `${device}__editor_open` }, "Opening the Addressing Editor…");
    }
    boardForm() {
        const body = form("addr-board-form");
        for (const [key, label] of [["card", "Card ID"], ["bus", "PCI bus"], ["opened", "Opened"], ["clock", "Reference clock"], ["mode", "Tone mode"], ["temperature", "Temperature"]]) {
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
    send(name, params, feedback) {
        this.refusal = "";
        return this.ctx.transport.send({ action: `${this.device}__editor_${name}`, ...params }, feedback);
    }
    output() { return this.state?.awgs.find(output => output.awg === this.awg) ?? this.state?.awgs[0]; }
    tonesOf(output) { return output?.tones ?? []; }
    shapes() { return this.state?.shapes ?? []; }
    frequencyScale() { return scaleOf(FREQUENCY_UNITS, this.frequencyUnit); }
    timeScale() { return scaleOf(TIME_UNITS, this.timeUnitName); }
    tickNs() { return this.catalog.tick_ns ?? TICK_NS; }
    number(text, integer) {
        const value = Number(text);
        if (text === "" || !Number.isFinite(value)) {
            this.refusal = `Not a number: ${text}`;
            this.showStrip();
            return null;
        }
        return integer ? Math.round(value) : value;
    }
    /** The program's rows: each top-level item, a block's gates under it unless it is folded. */
    entries(output) {
        const rows = [];
        (output?.program ?? []).forEach((item, at) => {
            rows.push({ key: pathKey([at]), path: [at], item, child: false });
            if (isBlock(item) && !this.collapsed.has(pathKey([at])))
                item.items.forEach((gate, inner) => rows.push({ key: pathKey([at, inner]), path: [at, inner], item: gate, child: true }));
        });
        return rows;
    }
    /** The gates by the tones' names, in a check combo; a block's row its fold, its count and its gates instead. */
    tonesCell(entry, cell, fresh) {
        const block = isBlock(entry.item);
        if (fresh || cell.dataset.kind !== (block ? "block" : "gate")) {
            cell.dataset.kind = block ? "block" : "gate";
            cell.replaceChildren();
            if (block) {
                const fold = element("button", "quiet glyph square disclosure");
                fold.type = "button";
                fold.addEventListener("click", () => { const key = this.blockKey(cell); if (this.collapsed.has(key))
                    this.collapsed.delete(key);
                else
                    this.collapsed.add(key); this.show(); });
                const count = new NumberBox("Repeat", true, () => [1, null], () => 1, value => this.editBlock(this.blockKey(cell), block => { block.repeat = value; }));
                count.spin.root.classList.add("addr-repeat");
                cell.count = count;
                cell.append(fold, element("span", "row-label", "Repeat ×"), count.spin.root, element("span", "note addr-block-note"));
            }
            else {
                const combo = new CheckCombo("no tones");
                combo.edited = values => this.editGate(this.entryOf(cell), gate => { gate.tones = values.map(Number); });
                cell.combo = combo;
                cell.append(combo.root);
            }
        }
        cell.dataset.path = entry.key;
        const tones = this.tonesOf(this.output());
        if (isBlock(entry.item)) {
            const folded = this.collapsed.has(entry.key);
            const fold = cell.querySelector(".disclosure");
            fold.classList.toggle("open", !folded);
            fold.title = folded ? "Show this block's gates" : "Fold this block's gates";
            cell.count.show(entry.item.repeat);
            setText(cell.querySelector(".addr-block-note"), `${entry.item.items.length} gate${entry.item.items.length === 1 ? "" : "s"}`);
        }
        else {
            const combo = cell.combo;
            combo.set(tones.map(tone => ({ value: String(tone.index), label: toneName(tone) })), entry.item.tones.map(String));
            combo.disabled = !this.state?.open;
        }
    }
    shapeCell(entry, cell, fresh) {
        if (isBlock(entry.item)) {
            if (cell.dataset.kind !== "block") {
                cell.dataset.kind = "block";
                cell.replaceChildren();
            }
            return;
        }
        if (fresh || cell.dataset.kind !== "gate") {
            cell.dataset.kind = "gate";
            const combo = new ComboBox(value => { if (value !== null)
                this.editGate(this.entryOf(cell), gate => { gate.shape = String(value); }); }, "no shape");
            cell.combo = combo;
            cell.replaceChildren(combo.root);
        }
        cell.dataset.path = entry.key;
        const combo = cell.combo;
        const names = this.shapes().map(shape => shape.name);
        combo.setChoices([...names, ...(entry.item.shape && !names.includes(entry.item.shape) ? [entry.item.shape] : [])].map(name => [name, name]));
        combo.value = entry.item.shape || null;
        combo.disabled = !this.state?.open;
    }
    previousCell(entry, cell, fresh) {
        if (isBlock(entry.item)) {
            if (cell.dataset.kind !== "block") {
                cell.dataset.kind = "block";
                cell.replaceChildren();
            }
            return;
        }
        if (fresh || cell.dataset.kind !== "gate") {
            cell.dataset.kind = "gate";
            const toggle = switchButton(on => this.editGate(this.entryOf(cell), gate => { gate.with_previous = on; }));
            toggle.title = "Start with the row before (its gap is not used)";
            cell.replaceChildren(toggle);
        }
        cell.dataset.path = entry.key;
        const toggle = cell.querySelector(".switch");
        setChecked(toggle, entry.item.with_previous);
        toggle.disabled = !this.state?.open;
    }
    entryOf(cell) { return this.entries(this.output()).find(entry => entry.key === cell.dataset.path); }
    blockKey(cell) { return cell.dataset.path ?? ""; }
    // ------------------------------------------------------------- intents
    chooseOutput(awg) { this.awg = awg; this.gate = this.tone = null; this.show(); }
    /** The whole program sent again with one change (the device takes the program whole). */
    setProgram(change, pick) {
        const output = this.output();
        if (!output)
            return;
        const items = clone(output.program);
        change(items);
        if (pick)
            this.gate = pathKey(pick);
        // The device takes the program as JSON text (its command schema has no free-form array).
        this.send("set_program", { awg: output.awg, items: JSON.stringify(items) });
    }
    editGate(entry, change) {
        if (!entry || isBlock(entry.item))
            return;
        this.setProgram(items => {
            const [at, inner] = entry.path;
            const holder = items[at];
            const gate = inner === undefined ? holder : holder.items[inner];
            change(gate);
        });
    }
    editBlock(key, change) {
        const at = Number(key.split(".")[0]);
        this.setProgram(items => { const block = items[at]; if (block && isBlock(block))
            change(block); });
    }
    picked() { return this.entries(this.output()).find(entry => entry.key === this.gate); }
    /** A new gate after the picked row (inside its block when it is a block's gate), else at the end. */
    addAfter() {
        const shape = this.shapes()[0]?.name ?? "";
        const gate = { tones: [], shape, scale: 0, phase: 0, gap_ns: 0, with_previous: false };
        const entry = this.picked();
        this.setProgram(items => {
            if (entry?.child) {
                items[entry.path[0]].items.splice(entry.path[1] + 1, 0, gate);
                this.gate = pathKey([entry.path[0], entry.path[1] + 1]);
            }
            else {
                const at = entry ? entry.path[0] + 1 : items.length;
                items.splice(at, 0, gate);
                this.gate = pathKey([at]);
            }
        });
    }
    /** A top-level gate becomes a block repeating it (twice); a block gives its gates back to the program. */
    groupOrUngroup() {
        const entry = this.picked();
        if (!entry || entry.child)
            return;
        const at = entry.path[0];
        this.setProgram(items => {
            const item = items[at];
            if (isBlock(item))
                items.splice(at, 1, ...item.items);
            else
                items.splice(at, 1, { repeat: 2, items: [item] });
        }, [at]);
    }
    move(step) {
        const entry = this.picked();
        if (!entry)
            return;
        this.setProgram(items => {
            const list = entry.child ? items[entry.path[0]].items : items;
            const at = entry.path[entry.path.length - 1], to = at + step;
            if (to < 0 || to >= list.length)
                return;
            [list[at], list[to]] = [list[to], list[at]];
            this.gate = pathKey(entry.child ? [entry.path[0], to] : [to]);
        });
    }
    copy() {
        const entry = this.picked();
        if (!entry)
            return;
        this.setProgram(items => {
            const list = entry.child ? items[entry.path[0]].items : items;
            const at = entry.path[entry.path.length - 1];
            list.splice(at + 1, 0, clone(list[at]));
            this.gate = pathKey(entry.child ? [entry.path[0], at + 1] : [at + 1]);
        });
    }
    removeEntry() {
        const entry = this.picked();
        if (!entry)
            return;
        this.setProgram(items => {
            const list = entry.child ? items[entry.path[0]].items : items;
            list.splice(entry.path[entry.path.length - 1], 1);
            this.gate = null;
        });
    }
    newTone() {
        const tones = this.tonesOf(this.output());
        const index = tones.length ? Math.max(...tones.map(tone => tone.index)) + 1 : 0;
        this.tone = String(index);
        this.send("set_tones", { awg: this.awg, tones: [{ index }] });
    }
    toneNumber(tone, field, text) {
        const value = this.number(text, true);
        if (value !== null)
            this.send("set_tones", { awg: this.awg, tones: [{ index: tone.index, [field]: value }] });
    }
    async rename() {
        if (this.shape === null)
            return;
        const name = await prompt("Rename shape", "Name", this.shape);
        if (name && name.trim() && name.trim() !== this.shape)
            this.send("rename_shape", { name: this.shape, new_name: name.trim() }, "Renaming the shape…");
    }
    /** A file's Browse…: the dialog's caption and filter as the editor's catalogue names them. */
    async browse(edit, file, title, filter) {
        const spec = this.catalog.files?.[file];
        const path = await this.ctx.transport.choosePath({ title: spec?.title ?? title, filter: spec?.filter ?? filter, start: edit.value });
        if (path)
            edit.value = path;
    }
    fileMenu() {
        new Menu([
            { label: "Import vendor CSV…", title: "Read a vendor CSV table into this output: its tones, a shape for each sequence, a gate for each", action: () => this.csvPopup.toggle() },
            { label: "Export for vendor software…", title: "Write this output's compiled program as the vendor software's CSV table", action: () => void this.exportCsv() },
        ]).openBelow(this.fileButton.root);
    }
    async exportCsv() {
        const label = this.output()?.label ?? `AWG${this.awg}`;
        const spec = this.catalog.files?.export_csv;
        const path = await this.ctx.transport.choosePath({ title: `${spec?.title ?? "Export"} · ${label}`, filter: spec?.filter ?? "Vendor CSV tables (*.csv)", start: spec?.name ?? "", save: true });
        if (path)
            this.send("export_csv", { awg: this.awg, path }, "Exporting the vendor table…");
    }
    // ------------------------------------------------------------- state
    update(state) {
        const device = this.ctx.latest.devices?.find(item => item.instance_id === this.device);
        const title = `${device?.role ?? this.device} Addressing Editor`;
        if (title !== this.named) {
            this.named = title;
            document.title = title;
        }
        if (state.error && state.request && !(this.state?.error && state.error.endsWith(this.state.error)))
            this.refusal = state.error;
        const message = state.addressing_editor;
        if (message && message.device === this.device && message.notice) {
            const notice = message.notice;
            if (notice.catalog)
                this.catalog = notice.catalog;
            const editor = (notice.state ?? notice);
            if ("status" in editor) {
                this.state = editor;
                this.refusal = "";
            }
        }
        this.show();
    }
    ready() { return Boolean(this.refusal) || this.state !== null; }
    status() { this.showStrip(); }
    show() {
        const state = this.state;
        this.showStrip();
        if (!state)
            return;
        const outputs = state.awgs;
        this.outputs.setChoices(outputs.map(output => [output.awg, output.label]));
        if (!outputs.some(output => output.awg === this.awg) && outputs[0])
            this.awg = outputs[0].awg;
        this.outputs.setCurrent(this.awg);
        this.outputs.disabled = !outputs.length;
        const output = this.output(), live = state.open, compiled = output?.compiled ?? null;
        const over = (item) => Boolean(item.compiled && item.compiled.peak_sum > item.amplitude_limit);
        // Header: where the output stands, and the card.
        if (output) {
            const stands = !live ? "card not open" : output.safe || state.safe ? "all off" : output.armed ? `armed, waiting for ${output.trigger_input ?? "its trigger"}` : "not armed";
            const gates = this.entries(output).filter(entry => !isBlock(entry.item)).length;
            setElided(this.headline, `${this.tonesOf(output).length} tones · ${gates} gate${gates === 1 ? "" : "s"} · ${stands}${state.dirty ? " · the draft differs from the card" : ""}`);
            setState(this.dot, !live || state.error ? "error" : output.safe || state.safe ? "warning" : output.armed ? "running" : "idle");
            this.dot.title = stands;
        }
        this.showBoard(state);
        // Program: its rows, its timing and what it compiles to, the lanes.
        this.timeUnits.value = this.timeUnitName;
        this.program.titles({ gap: `Gap (${this.timeUnitName})` });
        const entries = this.entries(output);
        if (this.gate !== null && !entries.some(entry => entry.key === this.gate))
            this.gate = null;
        this.program.setRows(entries, this.gate);
        this.program.disabled = !live;
        const entry = this.picked();
        this.group.text = entry && isBlock(entry.item) ? "Ungroup" : "Repeat";
        this.group.title = entry && isBlock(entry.item) ? "Give this block's gates back to the program" : "Repeat this gate as a block (one level: a block holds gates)";
        this.addGate.disabled = !live || !output;
        this.group.disabled = !live || !entry || entry.child;
        for (const button of [this.up, this.down, this.duplicate, this.remove])
            button.disabled = !live || !entry;
        this.fileButton.disabled = !live || !output;
        if (output) {
            this.ticks.show(output.segment_ticks);
            setText(this.tickTime.root, `= ${timeText(output.segment_ticks * this.tickNs() * 1e-9)}`);
        }
        this.ticks.disabled = !live || !output;
        const fact = (key, text) => { const readout = this.facts.get(key); if (readout)
            setText(readout.root, text); };
        if (compiled && output) {
            fact("duration", timeText(compiled.duration_ns * 1e-9));
            fact("segments", `${compiled.segments_used} / ${compiled.segments_limit}`);
            fact("resolution", timeText(compiled.resolution_ns * 1e-9));
            const where = compiled.peak_segment === null ? "before the trigger" : `segment ${compiled.peak_segment}`;
            fact("peak", `${compiled.peak_sum} / ${output.amplitude_limit}, ${where}`);
            const peak = this.facts.get("peak").root;
            peak.classList.toggle("error", over(output));
            this.peakLabel.classList.toggle("error", over(output));
            setTitle(peak, `The largest sum of the tones' amplitudes over the segments (and before the trigger), against the card's ${output.amplitude_limit}`);
        }
        else
            for (const key of this.facts.keys())
                fact(key, "—");
        const issues = compiled?.issues ?? [];
        if (JSON.stringify(issues) !== this.issues.dataset.words) {
            this.issues.dataset.words = JSON.stringify(issues);
            this.issues.replaceChildren(...issues.map(issue => { const line = element("p", "ink addr-issue", issue); line.dataset.state = "error"; line.title = issue; return line; }));
        }
        this.issues.hidden = !issues.length;
        this.showLanes(output);
        // Tones
        const tones = this.tonesOf(output);
        this.frequencyUnits.value = this.frequencyUnit;
        this.toneTable.titles({ frequency: `Frequency (${this.frequencyUnit})` });
        if (this.tone !== null && !tones.some(tone => String(tone.index) === this.tone))
            this.tone = null;
        this.toneTable.setRows(tones, this.tone);
        this.toneTable.disabled = !live;
        this.addTone.disabled = this.fillButton.disabled = !live || !output;
        this.removeTone.disabled = !live || this.tone === null;
        this.fillLabels.forEach((label, index) => setText(label, `${index ? "Spacing" : "Start"} (${this.frequencyUnit})`));
        // Shapes
        const shapes = this.shapes();
        if (this.shape !== null && !shapes.some(shape => shape.name === this.shape))
            this.shape = null;
        if (this.shape === null && shapes[0])
            this.shape = shapes[0].name;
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
        const held = outputs.filter(item => !item.compiled?.ok || over(item));
        const writable = state.write_enabled ?? (live && !held.length);
        this.write.disabled = !writable;
        this.write.setDirty(writable && state.dirty);
        this.write.title = !live ? "The card is not open" : held.length
            ? held.map(item => `${item.label}: ${item.compiled?.issues[0] ?? (over(item) ? `peak amplitude sum ${item.compiled?.peak_sum} is over ${item.amplitude_limit}` : "not compiled")}`).join("\n")
            : "Write both outputs' programs to the card and wait for the trigger; this becomes the device's saved configuration";
        this.revert.disabled = !live || !state.dirty;
        this.safe.disabled = !live;
        this.stop.disabled = this.trigger.disabled = !live || !output;
        this.stop.title = `Stop ${output?.label ?? "the output"}'s sequence`;
        this.trigger.title = `Trigger ${output?.label ?? "the output"}'s sequence once from the computer (a test; the experiment triggers it by hardware)`;
    }
    /** Every tone the program uses, a lane each; each gate where it landed, drawn as its shape at its scale (one
     * height for the whole output), its parameters in its tooltip; a click on one picks its row. */
    showLanes(output) {
        const shapes = new Map(this.shapes().map(shape => [shape.name, shape]));
        const tones = new Map(this.tonesOf(output).map(tone => [tone.index, tone]));
        const spans = (output?.lanes ?? []).flatMap(lane => lane.spans);
        const top = Math.max(1, ...spans.map(span => Math.abs(span.scale)));
        const end = Math.max(output?.compiled?.duration_ns ?? 0, ...spans.map(span => span.end_ns), 1);
        // A lane for each tone the program uses.
        const lanes = (output?.lanes ?? []).filter(lane => lane.spans.length).map(lane => {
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
    showShape(shape) {
        this.shapeBox.title = shape ? shape.name : "Shape";
        setElided(this.shapeSummary, shape ? `${shape.samples_amplitude.length} samples × ${timeText(shape.sample_ns * 1e-9)}${shape.source ? ` · from ${shape.source}` : ""}` : "No shape yet: Import shape…");
        if (!shape) {
            this.shapeView.set([], 1, null);
            return;
        }
        const span = shape.duration_ns * 1e-9;
        const phases = shape.samples_phase;
        const reach = phases?.length ? Math.max(1, ...phases.map(Math.abs)) : 1;
        this.shapeView.set([
            { key: "amplitude", label: "Amplitude (0 to 1)", items: [{ key: "amplitude", start: 0, end: span, samples: shape.samples_amplitude, height: 1, tip: `${shape.samples_amplitude.length} samples` }] },
            ...(phases?.length ? [{ key: "phase", label: `Phase (to ${reach} code)`, items: [{ key: "phase", start: 0, end: span, samples: phases.map(value => Math.abs(value) / reach), height: 1, tip: "phase codes" }] }] : []),
        ], span, null);
    }
    showBoard(state) {
        const board = state.board;
        const value = (key, text) => { const readout = this.boardValues.get(key); if (readout)
            readout.text = text; };
        value("card", cardId(board.card_id));
        value("bus", board.bus === null ? "—" : String(board.bus));
        value("opened", board.opened ? "Yes" : "No");
        value("clock", `${board.clock_mode}${board.clock_mhz === null ? "" : ` · ${board.clock_mhz} MHz`}`);
        value("mode", board.tone_mode);
        value("temperature", board.temperature_c === null ? "—" : `${board.temperature_c.toFixed(1)} °C`);
        const checks = state.hardware_checks ?? [];
        const words = checks.map(check => typeof check === "string" ? check : [check.title ?? check.text ?? "", check.title ? check.text ?? check.detail ?? "" : check.detail ?? ""].filter(Boolean).join(": "));
        if (JSON.stringify(words) !== this.checks.dataset.words) {
            this.checks.dataset.words = JSON.stringify(words);
            this.checks.replaceChildren(...words.map(text => element("p", "note wrap addr-check", text)));
        }
        this.checksTitle.hidden = !checks.length;
        this.boardButton.text = `Card ${cardId(board.card_id)}${board.temperature_c === null ? "" : ` · ${board.temperature_c.toFixed(1)} °C`}`;
    }
    showStrip() {
        const state = this.state;
        const idle = state ? (state.error ? [state.error, "error"] : [state.status, state.status_word]) : ["Opening the Addressing Editor…", "task"];
        const [text, word] = this.refusal ? [this.refusal, "error"] : queueStatus(this.ctx.transport, idle);
        this.strip.show(text, word);
    }
}
export const addressingEditor = (device) => (ctx) => new AddressingEditorWindow(ctx, device);
