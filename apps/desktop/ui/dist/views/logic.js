// The Task Console's Logic rows and Edit pages (v2 LogicRowView,
// LogicEditorView).  Both draw one node's projection and send its intents;
// admission, follow intent, restarts and claims are the workbench's.
import { Field, Legend, Readout, StatusLine, assign, command, element, fieldKind, form, heldNote, row as formRow, sectionTitle, setChecked, setState, setTitle, shareLabelColumn, shifted, showHeld, switchButton, } from "../fluent/index.js";
import { Menu } from "../fluent/menu.js";
import { KEPT_LOCK, NodeEditors, editorModels, editorProblem, nodeModel } from "./node_editors/index.js";
/** The held note's lines: the Task gate, then each reason several rows share. */
const NEWLINE = "\n";
/** Every word the Start slot can say, on the row and on its Edit page. */
export const START_LABELS = ["Start", "Restart", "Starting…"];
/** Each node state as the status word it is drawn with (v2 STATE_WORDS): a
 * draft is as calm as a stopped node -- what keeps it from starting is
 * something to fill in, not a fault. */
const STATE_WORDS = { idle: "idle", draft: "idle", running: "running", warning: "warning", error: "error" };
/** The kind column's words, one width on every row. */
const KIND_WORDS = { measurement: "(measurement)", processor: "(processor)", task: "(task)", panel_publisher: "(panel publisher)" };
const kindWords = (kind) => KIND_WORDS[kind] ?? `(${kind})`;
/** What Start does now, one rule for the row and its Edit page: Restart while
 * there is anything to stop, Starting… while its start waits. */
export function startLabel(projection) {
    return projection.pending ? "Starting…" : projection.canStop ? "Restart" : "Start";
}
/** A workbench row as a node projection. */
export function projectRow(row) {
    return {
        id: row.node_id,
        name: row.name,
        details: [row.type_id, `Internal ID: ${row.node_id}`],
        kind: row.node_kind,
        state: row.state,
        status: row.status,
        canStart: row.can_start,
        canStop: row.can_stop,
        pending: row.phase === "waiting",
        edited: row.edited,
        previewOffered: row.preview_offered,
        autoPreview: row.auto_preview,
        // v2 PublishedItemsLegend rows: the output's own name (signal_output_name) and its shape.
        outputs: row.outputs.map(output => [output.signal.split("/").pop() ?? output.label, output.shape || "—", `${output.signal} · ${output.contract}`]),
    };
}
/** One logic node on the Logic page: dot, name, kind and status in fixed
 * columns, then Plot, Start, Stop, Edit and the two-click ×; its outputs as
 * chips under the line.  Start and Stop are two fixed slots that are always
 * there, so nothing moves when a run begins. */
export class LogicRowView {
    id;
    root = element("article", "card bordered logic-row");
    dot = element("span", "dot");
    name = new Readout("", false, true);
    kind = element("span", "kind-column");
    status = element("span", "status-text ink logic-status");
    plot;
    start;
    stop;
    remove;
    legend = new Legend();
    projection = null;
    constructor(id, intents) {
        this.id = id;
        this.plot = switchButton(on => intents.preview(this.id, on), "Plot");
        this.plot.classList.add("row-switch");
        this.plot.title = "Open this node's plot panel when it starts";
        this.start = command("Start", () => intents.start(this.id), { words: START_LABELS });
        this.stop = command("Stop", () => intents.stop(this.id), { role: "destructive" });
        const edit = command("Edit", () => intents.edit(this.id));
        this.remove = command("×", () => intents.remove(this.id), { role: "destructive", glyph: true, square: true, confirm: "remove this node" });
        // The kind column is as wide as its widest word on every row.
        for (const words of Object.values(KIND_WORDS))
            this.kind.append(element("span", "", words));
        this.kind.append(element("span", "current"));
        this.name.root.classList.add("logic-name");
        const top = element("div", "logic-top");
        top.append(this.dot, this.name.root, this.kind, this.status, this.plot, this.start.root, this.stop.root, edit.root, this.remove.root);
        this.root.append(top, this.legend.root);
        this.root.dataset.node = id;
    }
    update(projection, takeover) {
        this.projection = projection;
        this.name.text = projection.name;
        setTitle(this.name.root, [projection.name, ...projection.details].filter(Boolean).join(" · "));
        const words = kindWords(projection.kind);
        const current = this.kind.querySelector(".current");
        if (current.textContent !== words)
            current.textContent = words;
        const word = STATE_WORDS[projection.state];
        setState(this.dot, word);
        setState(this.status, word);
        if (this.status.textContent !== projection.status) {
            this.status.textContent = projection.status;
            this.status.title = projection.status;
        }
        assign(this.plot, "hidden", !projection.previewOffered);
        setChecked(this.plot, projection.autoPreview);
        // A running Task owns the console: rows stay readable, and the task's
        // own row keeps its Stop (the strip's Stop task is the same command).
        const free = !takeover.active;
        this.start.text = startLabel(projection);
        this.start.disabled = !free || !projection.canStart || projection.pending;
        this.stop.disabled = !projection.canStop || !(free || takeover.owns);
        assign(this.plot, "disabled", !free);
        this.remove.disabled = !free;
        for (const node of [this.dot, this.status, this.plot, this.start.root, this.stop.root, this.remove.root])
            node.classList.toggle("kept-place", Boolean(projection.publisher));
        this.legend.setRows(projection.outputs);
    }
    get state() { return this.projection ? STATE_WORDS[this.projection.state] : "idle"; }
}
/** A node's Start (start_node) and this window's edits of its draft (edit_node, revert_node), for
 * every page that starts nodes.  A Start clicked while an edit of its node sent from here is
 * unanswered waits -- the node says "Starting…" (`waits`) -- and goes once they are answered,
 * with the revision read at the click chained through their replies: the operator's own edits
 * are part of what they start, while a change from elsewhere, before or after them, still has the
 * host refuse it (expected_draft_revision).  A Stop or a Remove of the node cancels it (`cancel`):
 * the operator's last action wins. */
export class NodeStarts {
    transport;
    rows;
    /** Per node: its edits sent from here whose replies have not come, in order, and the revision a waiting Start goes with (null: none waits). */
    nodes = new Map();
    constructor(transport, rows) {
        this.transport = transport;
        this.rows = rows;
    }
    /** An edit of node `id`'s draft, sent now; one the host will answer (not a shared view's) is awaited. */
    edit(id, command, feedback) {
        const request = this.transport.send(command, feedback);
        if (this.transport.pending.has(request))
            this.node(id).edits.push(request);
        return request;
    }
    /** The operator's Start: sent now with the revision this window read, or, an edit of its own still
     * on its way, once they are answered (true: it waits). */
    start(id) {
        if (this.waits(id))
            return true;
        const revision = this.row(id)?.draft_revision;
        if (revision === undefined || !this.nodes.get(id)?.edits.length) {
            this.send(id, revision);
            return false;
        }
        this.node(id).start = revision;
        return true;
    }
    /** A Stop or a Remove of the node: its waiting Start no longer goes (true: one waited). */
    cancel(id) {
        const node = this.nodes.get(id);
        if (!node || node.start === null)
            return false;
        node.start = null;
        return true;
    }
    waits(id) { return (this.nodes.get(id)?.start ?? null) !== null; }
    /** Each state the page takes: only the one that is an edit's reply (`state.request`) settles that
     * edit -- what else reads the answer before it (the board, the status line) has no reply to read.
     * Of a node whose Start waits, the reply takes its revision on to the one the edit left only where
     * the edit started from it (draft_revision_before): something changed elsewhere before the edit
     * leaves it, for the host to refuse, and so does a refusal; once its node has no edit left the
     * Start goes.  Edits sent after the click ride along and put the Start off until they are
     * answered (a Revert after it restarts the reverted draft): taking the draft as it stood at the
     * click would bring back the refusal of the first click. */
    settle(state) {
        for (const [id, node] of this.nodes) {
            const at = state.request === undefined ? -1 : node.edits.indexOf(state.request);
            if (at < 0)
                continue;
            node.edits.splice(at, 1);
            const reply = state.error ? undefined : state.result;
            if (node.start !== null && reply?.draft_revision_before === node.start && typeof reply.draft_revision === "number")
                node.start = reply.draft_revision;
            if (node.edits.length)
                return;
            this.nodes.delete(id);
            if (node.start !== null)
                this.send(id, node.start);
            return;
        }
    }
    send(id, revision) {
        this.transport.send({ action: "start_node", node: id, ...(revision === undefined ? {} : { expected_draft_revision: revision }) }, `Starting ${this.row(id)?.name ?? id}…`);
    }
    row(id) { return this.rows().find(row => row.node_id === id); }
    node(id) {
        let node = this.nodes.get(id);
        if (!node)
            this.nodes.set(id, node = { edits: [], start: null });
        return node;
    }
}
/** One node's Edit page: what it is and how it stands, its Name, its source
 * and devices, its files and its parameters in one label column, and the
 * action bar (Remove … Revert, Plot, Start, Stop).  Only the rows scroll. */
export class LogicEditorView {
    id;
    intents;
    root = element("section", "logic-editor");
    title = new Readout("", true, true);
    kind = element("span", "note");
    statusLine = new StatusLine();
    /** The console's Task gate, said once for the page (its rows are `held`). */
    held = heldNote();
    body = element("div", "logic-editor-body");
    footer = element("div", "logic-editor-actions");
    form = form();
    fields = new Map();
    unitChoices = {};
    shownUnits = new Map();
    plot;
    start;
    stop;
    revert;
    remove;
    row = null;
    projection = null;
    groupTitles = new Map();
    roiChoices = [];
    copyArea = command("Use image area…", () => {
        const copy = (area) => this.intents.editDraft(this.id, { values: area.values }, "analysis ROI");
        if (this.roiChoices.length === 1)
            copy(this.roiChoices[0]);
        else
            new Menu(this.roiChoices.map(area => ({ label: area.label, action: () => copy(area) }))).openBelow(this.copyArea.root);
    });
    clearArea = command("Full frame", () => this.intents.editDraft(this.id, {
        values: { roi_x: null, roi_y: null, roi_width: null, roi_height: null },
    }, "analysis ROI"));
    // A setting row's commands stand in its control cell, on its line (a form's closing .form-actions row, put
    // here, kept its section gap above them: the commands 4 px below the row's words).
    roiRow = formRow("Image area", this.copyArea.root, this.clearArea.root);
    /** The node's own editors. */
    editors;
    /** Why the node's editor model could not be had for this draft (`editor_facts_error`). */
    editorError = element("p", "field-error editor-error");
    artifactFields = new Map();
    revertRequest = null;
    constructor(id, intents) {
        this.id = id;
        this.intents = intents;
        const header = element("div", "logic-editor-header");
        const titleRow = element("div", "logic-editor-title");
        this.title.root.classList.add("heading");
        titleRow.append(this.title.root, this.kind);
        header.append(titleRow, this.statusLine.root, this.held);
        this.statusLine.text.classList.add("wrap");
        this.editorError.hidden = true;
        this.body.append(this.form, this.editorError);
        this.editors = new NodeEditors({
            edit: (values, what) => intents.editDraft(id, { values }, what),
            editArtifacts: (inputs, what) => intents.editDraft(id, { artifact_inputs: inputs }, what),
            choose: ask => intents.choose(ask),
        });
        const footer = this.footer;
        this.remove = command("Remove", () => intents.remove(id), { role: "destructive", confirm: "remove this node" });
        this.revert = command("Revert", () => { this.revertRequest = intents.revert(id); }, { role: "destructive",
            title: "Discard this page's edits and put back the configuration the running node uses; the edits do not come back" });
        this.plot = switchButton(on => intents.preview(id, on), "Plot");
        this.plot.classList.add("row-switch");
        this.plot.title = "Open this node's plot panel when it starts";
        this.start = command("Start", () => intents.start(id), { role: "primary", words: [...START_LABELS, "Restart*"] });
        this.stop = command("Stop", () => intents.stop(id), { role: "destructive" });
        footer.append(this.remove.root, element("span", "spacer"), this.revert.root, this.plot, this.start.root, this.stop.root);
        this.root.append(header, this.body, footer);
        // The page's one label column (v2 LogicEditorView._label_width), shared by
        // its form and its node editor; measured again when the page is laid out
        // anew (shown, resized) -- in that frame, before it is painted.
        new ResizeObserver(() => { if (this.editors.length || this.row?.editor_facts?.analysis_roi)
            this.fitLabels(); }).observe(this.body);
    }
    /** The label column, measured in the frame this update is drawn in (the browser lays the
     * page out for it anyway), never right after this update wrote the DOM. */
    shareLabels() {
        if (this.labelsQueued)
            return;
        this.labelsQueued = true;
        requestAnimationFrame(() => this.fitLabels());
    }
    fitLabels() {
        this.labelsQueued = false;
        shareLabelColumn(this.body, this.editors.labelFloor());
    }
    labelsQueued = false;
    /** Only a successful explicit replacement discards per-axis editor memory. */
    resetLocalState() { this.editors.reset(); }
    /** The node's page from its workbench row; `projection` is the row's
     * drawn words, `takeover` the console-wide Task gate. */
    update(row, projection, takeover, request, failed = false) {
        if (request === this.revertRequest) {
            this.revertRequest = null;
            if (!failed)
                this.resetLocalState();
        }
        this.row = row;
        this.projection = projection;
        this.title.text = projection.name;
        setTitle(this.title.root, [projection.name, ...projection.details].join(" · "));
        const kind = kindWords(projection.kind);
        if (this.kind.textContent !== kind)
            this.kind.textContent = kind;
        this.statusLine.show(projection.status, STATE_WORDS[projection.state]);
        const locked = takeover.active ? "A running task owns the console: editing is locked until it ends" : "";
        const specs = [];
        // THE NAME: what the node is called on its row, this page and its tab.
        specs.push({ key: "name", spec: { name: "name", label: "Name", kind: "text", value: row.name, required: false, allow_none: true,
                description: `Internal ID: ${row.node_id}`, placeholder: row.node_id }, commit: value => this.intents.rename(row.node_id, String(value ?? "")) });
        // The dataset input the draft uses, under its own words (v2 source_required, source_label).
        const sourceLabel = row.source_label;
        if (sourceLabel) {
            specs.push({ key: "source", spec: { name: "source_signal", label: sourceLabel, kind: "choice", value: row.source_signal, required: true, allow_none: true,
                    placeholder: "(not selected)", choices: row.source_choices, ...(row.source_tree ? { tree: row.source_tree } : {}), held: locked },
                commit: value => this.intents.editDraft(row.node_id, { source_signal: value }, sourceLabel) });
        }
        // A device a field turns on stands under that field (as Occupancy's post-selection rows stand
        // under its switch); the others stand here, before the fields.
        const gates = row.device_gates ?? {};
        const drawnFields = new Set(row.controls.filter(control => !control.hidden).map(control => control.name));
        const underField = new Map();
        for (const [argument, choices] of Object.entries(row.device_choices)) {
            const label = row.device_labels[argument] ?? argument;
            // v2 _add_selector_row(_device_label(name)): a device row carries no ` *` (only Signal does).
            const item = { key: `device:${argument}`, spec: { name: `device-${argument}`, label, kind: "choice", value: row.device_keys[argument] ?? null,
                    required: false, allow_none: true, placeholder: "(not selected)", choices, held: locked },
                commit: (value) => this.intents.editDraft(row.node_id, { device_keys: { [argument]: value } }, label) };
            const gate = gates[argument];
            if (gate && drawnFields.has(gate))
                underField.set(gate, [...(underField.get(gate) ?? []), item]);
            else
                specs.push(item);
        }
        // The node's own editors (one model, or a stack of them) draw the fields
        // and files their models say they manage: the draft's model, else the node's
        // last one of this same draft, locked (nodeModel).
        const model = nodeModel(row);
        // These ladders are properties of the node's units; keep them while a draft edit is awaiting its facts.
        if (model.facts?.unit_choices)
            this.unitChoices = model.facts.unit_choices;
        const order = this.editors.reconcile(editorModels(model.facts));
        // The editors stand after the form and its error, in their models' order.
        const placed = [...this.body.children].slice(2);
        if (placed.length !== order.length || placed.some((node, index) => node !== order[index]))
            this.body.append(...order);
        const drawn = this.editors.models;
        const managed = new Set(drawn.flatMap(model => model.manages));
        const managedFiles = new Set(drawn.flatMap(model => model.manages_artifacts ?? []));
        for (const control of row.controls) {
            if (managed.has(control.name) || control.hidden)
                continue;
            specs.push({ key: `value:${control.name}`, group: control.group, spec: this.numericUnits({ ...control, held: locked }),
                commit: value => this.intents.editDraft(row.node_id, { values: { [control.name]: value } }, control.label) });
            for (const device of underField.get(control.name) ?? [])
                specs.push({ ...device, group: control.group });
            underField.delete(control.name);
        }
        // A gate an editor draws: its devices after the form's fields.
        for (const devices of underField.values())
            specs.push(...devices);
        // A reason several rows share is said once above them (with the Task gate), and those
        // rows are held; a reason of one row stays under it.
        const byReason = new Map();
        for (const item of specs) {
            const reason = item.spec.unavailable_reason;
            if (reason)
                byReason.set(reason, [...(byReason.get(reason) ?? []), item.spec.label || item.spec.name]);
        }
        const shared = [...byReason].filter(([, rows]) => rows.length > 1);
        for (const item of specs) {
            const reason = item.spec.unavailable_reason;
            if (reason && shared.some(([text]) => text === reason))
                item.spec = { ...item.spec, unavailable_reason: "", held: item.spec.held || reason };
        }
        showHeld(this.held, [locked, ...shared.map(([reason, rows]) => `${reason}: ${rows.join(", ")}`)].filter(Boolean).join(NEWLINE));
        const alive = new Set(specs.map(item => item.key));
        for (const [key, field] of this.fields)
            if (!alive.has(key)) {
                field.root.remove();
                this.fields.delete(key);
            }
        if (!model.facts?.analysis_roi || model.kept)
            this.roiRow.remove();
        let cursor = this.form.firstElementChild;
        const place = (node) => { if (node !== cursor)
            this.form.insertBefore(node, cursor);
        else
            cursor = cursor.nextElementSibling; };
        // A section title where the fields' group changes (AuthoringField.group).
        const titles = new Set();
        let group;
        // The files the node reads stand after its devices, before its fields (v2 artifact_form).
        const artifacts = this.artifactRows(row, managedFiles, locked, request, failed);
        let filed = false;
        for (const item of specs) {
            if (!filed && item.key.startsWith("value:")) {
                artifacts.forEach(place);
                filed = true;
            }
            if (item.group && item.group !== group) {
                titles.add(item.group);
                let title = this.groupTitles.get(item.group);
                if (!title) {
                    title = sectionTitle(item.group);
                    this.groupTitles.set(item.group, title);
                }
                place(title);
            }
            group = item.group ?? group;
            if (item.key === "value:roi_x" && model.facts?.analysis_roi && !model.kept) {
                this.roiChoices = this.intents.cameraAreas?.(row.device_keys.camera ?? "", model.facts.analysis_roi) ?? [];
                this.copyArea.disabled = Boolean(locked) || this.roiChoices.length === 0;
                this.copyArea.title = this.roiChoices.length ? "Use the selected rectangle on a sensor image from this camera"
                    : "Draw an Area on a panel showing this camera's frames (an image, or a grid of its frames), then use it here";
                this.clearArea.disabled = Boolean(locked) || ["roi_x", "roi_y", "roi_width", "roi_height"].every(name => row.values[name] == null);
                place(this.roiRow);
            }
            let field = this.fields.get(item.key);
            if (field && field.kind !== fieldKind(item.spec)) {
                // A row rebuilt as another kind (a text that became a choice of its pulse's names) may be where the next row goes.
                if (field.root === cursor)
                    cursor = cursor.nextElementSibling;
                field.root.remove();
                this.fields.delete(item.key);
                field = undefined;
            }
            if (!field) {
                const commit = item.commit;
                field = new Field(`${row.node_id}-edit`, item.spec, { commit: (value, spec) => {
                        const decade = spec.units?.find(choice => choice.value === spec.unit)?.decade;
                        return commit(typeof value === "number" && typeof decade === "number" ? shifted(value, decade) : value);
                    }, unit: (symbol, spec) => this.pickUnit(item.key, symbol, spec), browse: ask => this.intents.choose(ask),
                    refresh: () => this.intents.check(row.node_id) });
                this.fields.set(item.key, field);
            }
            else
                field.update(item.spec, request, failed);
            place(field.root);
        }
        if (!filed)
            artifacts.forEach(place);
        for (const [name, title] of this.groupTitles)
            if (!titles.has(name)) {
                title.remove();
                this.groupTitles.delete(name);
            }
        // Whatever stands after the last placed row is no longer the node's.
        while (cursor) {
            const next = cursor.nextElementSibling;
            cursor.remove();
            cursor = next;
        }
        const problem = editorProblem(row);
        if (this.editorError.textContent !== problem)
            this.editorError.textContent = problem;
        assign(this.editorError, "hidden", !problem);
        if (this.editors.length) {
            if (this.editors.update(row, locked || (model.kept ? KEPT_LOCK : ""), model.kept))
                this.shareLabels();
        }
        else if (model.facts?.analysis_roi) {
            if (!this.body.style.getPropertyValue("--label-width"))
                this.shareLabels();
        }
        else
            this.body.style.removeProperty("--label-width");
        const free = !takeover.active;
        assign(this.plot, "hidden", !projection.previewOffered);
        setChecked(this.plot, projection.autoPreview);
        assign(this.plot, "disabled", !free);
        this.start.text = startLabel(projection);
        this.start.setDirty(projection.edited && projection.canStop);
        this.start.disabled = !free || !projection.canStart || projection.pending;
        this.stop.disabled = !projection.canStop || !(free || takeover.owns);
        this.revert.disabled = !projection.edited || !free;
        this.remove.disabled = !free;
    }
    complete(request, failed = false) { for (const field of [...this.fields.values(), ...this.artifactFields.values()])
        field.complete(request, failed); }
    /** The node authors a number in one unit; its preferred display unit and registry choices opt it into the picker. */
    numericUnits(control) {
        if (!control.unit || !control.display_unit || (control.kind !== "integer" && control.kind !== "number"))
            return control;
        const units = this.unitChoices[control.unit];
        const choice = units?.find(item => item.value === (this.shownUnits.get(control.name) ?? control.display_unit));
        if (!choice || typeof choice.decade !== "number")
            return control;
        const decade = choice.decade;
        const shown = (value) => typeof value === "number" ? shifted(value, -decade) : value;
        return { ...control, kind: "number", unit: choice.value, units, value: typeof control.value === "number" ? shifted(control.value, -decade) : control.value,
            minimum: shown(control.minimum), maximum: shown(control.maximum), step: shown(control.step ?? (control.kind === "integer" ? 1 : null)),
            integer_unit: control.kind === "integer" ? { symbol: control.unit, decade } : undefined };
    }
    pickUnit(key, symbol, spec) {
        const control = this.row?.controls.find(item => item.name === spec.name), field = this.fields.get(key);
        const previous = spec.units?.find(item => item.value === spec.unit)?.decade;
        const next = spec.units?.find(item => item.value === symbol)?.decade;
        if (!control || !field || typeof previous !== "number" || typeof next !== "number")
            return;
        const displayed = field.value;
        this.shownUnits.set(spec.name, symbol);
        field.update(this.numericUnits({ ...control, held: spec.held, unavailable_reason: spec.unavailable_reason }));
        field.respell(typeof displayed === "number" ? shifted(displayed, previous - next) : displayed);
    }
    /** The files a node reads (v2 artifact_form): each declared input under its
     * own label, a path with Browse... (the window's file dialog) -- or, for one
     * that claims frames and no editor draws, what it claims -- then Refresh
     * files to re-read them after they were written elsewhere (check_node). */
    artifactRows(row, managed, locked, request, failed = false) {
        const declared = row.artifact_specs ?? Object.keys(row.artifact_inputs).map(name => ({ name, label: name, file_filter: "", required: true, frame_claims: false }));
        const specs = declared.filter(spec => !managed.has(spec.name));
        const alive = new Set(specs.filter(spec => !spec.frame_claims).map(spec => spec.name));
        for (const [name, field] of this.artifactFields)
            if (!alive.has(name)) {
                field.root.remove();
                this.artifactFields.delete(name);
            }
        return specs.map(spec => {
            const label = spec.label || spec.name;
            const value = row.artifact_inputs[spec.name];
            if (spec.frame_claims) {
                const claims = Array.isArray(value) ? value.map(file => file.frames?.length ? `${file.path} (${file.frames.join(", ")})` : file.path).join("; ") : "";
                return formRow(label, new Readout(claims || "No files chosen").root);
            }
            const control = { name: spec.name, label, kind: "path", value: typeof value === "string" ? value : "",
                required: spec.required, filter: spec.file_filter, refreshable: true, held: locked };
            let field = this.artifactFields.get(spec.name);
            if (!field) {
                field = new Field(`${row.node_id}-artifact`, control, {
                    commit: value => this.intents.editDraft(row.node_id, { artifact_inputs: { [spec.name]: String(value ?? "") } }, label),
                    browse: ask => this.intents.choose(ask), refresh: () => this.intents.check(row.node_id),
                });
                this.artifactFields.set(spec.name, field);
            }
            else
                field.update(control, request, failed);
            return field.root;
        });
    }
    get name() { return this.projection?.name ?? this.id; }
    get edited() { return Boolean(this.row?.edited); }
}
/** A panel publisher's page (v2: LogicEditorView without actions): one
 * switch per output the panel can publish, each naming the signal it
 * publishes as; the panel stays where it is, only what it offers changes. */
export class PublisherEditorView {
    id;
    publish;
    root = element("section", "logic-editor");
    title = new Readout("", true, true);
    body = element("div", "logic-editor-body");
    form = form();
    fields = new Map();
    held = heldNote();
    constructor(id, publish) {
        this.id = id;
        this.publish = publish;
        const header = element("div", "logic-editor-header");
        const titleRow = element("div", "logic-editor-title");
        this.title.root.classList.add("heading");
        titleRow.append(this.title.root, element("span", "note", "(panel publisher)"));
        header.append(titleRow, this.held);
        this.body.classList.add("publisher-body");
        this.body.append(this.form);
        this.root.append(header, this.body);
    }
    update(name, outputs, locked, request, failed = false) {
        this.title.text = `${name} outputs`;
        showHeld(this.held, locked);
        const alive = new Set(outputs.map(output => output.name));
        for (const [key, field] of this.fields)
            if (!alive.has(key)) {
                field.root.remove();
                this.fields.delete(key);
            }
        for (const output of outputs) {
            const spec = { name: output.name, label: output.label, kind: "boolean", value: output.published, required: false,
                description: `publishes as ${output.signal}`, held: locked };
            let field = this.fields.get(output.name);
            if (!field) {
                // One switch is one output (the board merges it, v2 update_panel_published_outputs).
                field = new Field(`publisher-${this.id}`, spec, { commit: value => this.publish({ [output.name]: Boolean(value) }) });
                this.fields.set(output.name, field);
                this.form.append(field.root);
            }
            else
                field.update(spec, request, failed);
        }
    }
}
