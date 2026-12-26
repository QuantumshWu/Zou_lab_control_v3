// v2 PanelEditorView: one board panel's Edit page in the Task Console. Its
// picture is the panel held still on one read (the Edit, `edit-<panel>`, a
// panel of the live document the host keeps on that read); its settings are
// the panel's own, shown in place (Panel / Semantic / Display / Fit) and
// shared with the board's card both ways; Refresh snapshot takes the panel's
// newest data; Direct producer opens the node that makes the signal; Save
// figure writes the held picture and its archive (v2's inline group), and
// asks before writing over either file.
import { assign, command, element, Field, form, note, Readout, sectionTitle, shareLabelColumn, wholeText, type Command } from "../fluent/index.js";
import type { Panel } from "../protocol.js";
import type { Transport } from "../transport.js";
import type { LogicRow } from "../workbench.js";
import type { PanelBoard, PanelView } from "./board.js";
import { SaveFigure } from "./save_figure.js";
import { NodeEditors, READ_ONLY, editorModels, editorProblem, nodeModel } from "./node_editors/index.js";

/** What the host says of an Edit's held read (state panels[].edit). */
export type EditInfo = { panel: string; at_ms: number; revision: number; advanced: boolean; shape: number[]; status: string };
export class PanelEditView {
  readonly root = element("section", "logic-editor panel-edit");
  private title = new Readout("", true, true);
  private kind = element("span", "note");
  private forms = element("div", "panel-edit-forms");
  private holder = element("div", "panel-edit-surface");
  private held = element("p", "note panel-edit-held");
  private refresh: Command;
  private producerText = element("p", "note panel-edit-held");
  /** The producer's draft fields a selector of this panel writes, read only (v2 producer_form)... */
  private producerForm = form();
  private producerFields = new Map<string, Field>();
  /** ...but one the producer's own editor manages is drawn by that editor, read only, as its Logic
   * page draws it (v2's producer ui_contributions): a seamless scan's plan as its axis rows. */
  private producerEditors = new NodeEditors(READ_ONLY);
  /** Why the producer's editor model could not be had for its draft, as its Logic page says it. */
  private producerError = element("p", "field-error editor-error");
  private producerDrawn = element("div", "panel-edit-producer");
  private openProducer: Command;
  private producerNode = "";
  /** The page's labels as last measured into its one column. */
  private labels = "";
  private adopted: PanelView | null = null;
  private words = "";
  private saving: SaveFigure;
  private body: HTMLDivElement;

  constructor(readonly edit: string, readonly panel: string, private board: PanelBoard,
              send: (command: { action: string; [key: string]: unknown }, feedback?: string) => number, openNode: (node: string) => void,
              private transport: Transport) {
    const header = element("div", "logic-editor-header");
    const titleRow = element("div", "logic-editor-title");
    this.title.root.classList.add("heading");
    this.kind.title = "The plot kind is fixed when the panel is added";
    titleRow.append(this.title.root, this.kind);
    header.append(titleRow);
    this.refresh = command("Refresh snapshot", () => send({ action: "refresh_panel_edit", panel }, "Refreshing the snapshot…"));
    this.openProducer = command("Open producer", () => { if (this.producerNode) openNode(this.producerNode); }, { title: "Open this node's existing Logic Edit tab" });
    const snapshot = element("div", "card bordered panel-edit-card");
    const refreshRow = element("div", "form-actions");
    refreshRow.append(this.refresh.root);
    snapshot.append(sectionTitle("Frozen snapshot"), this.holder, this.held, refreshRow);
    const producer = element("div", "card bordered panel-edit-card");
    const producerRow = element("div", "form-actions");
    producerRow.append(element("span", "spacer"), this.openProducer.root);
    this.producerError.hidden = true;
    producer.append(sectionTitle("Direct producer"), this.producerText, this.producerForm, this.producerError, this.producerDrawn, producerRow);
    this.saving = new SaveFigure(transport, edit);
    const save = element("div", "card bordered panel-edit-card");
    const saveRow = element("div", "form-actions");
    saveRow.append(element("span", "spacer"), this.saving.command.root);
    save.append(sectionTitle("Save figure"), this.saving.rows, saveRow);
    // v2: the page's heading scrolls with its cards.
    const body = element("div", "logic-editor-body");
    body.append(header, this.forms, snapshot, producer, save);
    this.body = body;
    this.holder.append(note("No frozen plot surface", true));
    this.held.textContent = "No frozen snapshot";
    this.root.append(body);
  }

  /** Each accepted state: the Edit's card (adopted once), what it holds, its producer. */
  update(row: Panel & { edit?: EditInfo }, name: string, logic: LogicRow[], today: string): void {
    const view = this.board.views.get(this.edit);
    if (view && view !== this.adopted) {
      this.adopted = view;
      this.holder.replaceChildren(view.root);
      view.inline(this.forms);
    }
    // Saved where the day's data goes, called after the panel, until the operator says otherwise.
    this.saving.update(today, name, Boolean(row.edit && row.frame));
    this.title.text = name;
    // v2: the kind, and a grid's cell kind when one is named.
    const cell = row.form?.controls?.find(control => control.section === "semantic" && control.name === "cell_kind")?.value;
    const kind = `(${(row.kind || "automatic").replace("_", " ")}${typeof cell === "string" && cell ? ` · ${cell.replace("_", " ")} cells` : ""})`;
    if (this.kind.textContent !== kind) this.kind.textContent = kind;
    // v2 _snapshot_text: Signal, revision, shape, and what Save keeps.
    const edit = row.edit;
    const signal = row.binding?.signal ?? "";
    const signalText = (this.board.signals.find(item => item.id === signal)?.label ?? signal).replace(/^@logic\//, "") || "(unknown)";
    const shape = edit ? (edit.shape.length === 1 ? `(${edit.shape[0]},)` : `(${edit.shape.join(", ")})`) : "";
    const words = edit ? `Signal: ${signalText} · revision ${edit.revision} · shape ${shape} · ${edit.status}` : "No frozen snapshot is displayed.";
    if (words !== this.words) { this.words = words; this.held.textContent = words; }
    // The live data has moved on from the held read: said in the warning colour, so Save is not mistaken for the newest.
    this.held.classList.toggle("warning", Boolean(edit?.advanced));
    // The node that makes the signal (v2 Direct producer): @logic/<node>/<output>.
    const node = /^@logic\/([^/]+)\//.exec(signal)?.[1] ?? "";
    const producer = logic.find(item => item.node_id === node);
    this.producerNode = producer ? node : "";
    const text = producer ? `Logic node: ${producer.name}` : "This signal has no editable direct producer.";
    if (this.producerText.textContent !== text) this.producerText.textContent = text;
    this.openProducer.disabled = !producer;
    // Its selector-linked draft fields, as the draft holds them, never edited here: each of its
    // editors that manages one draws what it manages (v2: a contribution whose managed fields meet
    // the linked ones), and the form the linked fields no editor draws.
    const linked = new Set(producer?.form.selector_fields ?? []);
    // Its model as its Logic page draws it (nodeModel): here read only in any case.
    const model = producer ? nodeModel(producer) : { facts: null, kept: false };
    const editors = this.producerEditors.reconcile(editorModels(model.facts).filter(item => item.manages.some(name => linked.has(name))));
    if (editors.length !== this.producerDrawn.children.length || editors.some((root, index) => this.producerDrawn.children[index] !== root)) this.producerDrawn.replaceChildren(...editors);
    if (producer) this.producerEditors.update(producer, "Shown read only: Open producer to edit it", model.kept);
    const drawn = new Set(this.producerEditors.models.flatMap(model => model.manages));
    const shown = (producer?.form.controls ?? []).filter(control => linked.has(control.name) && !drawn.has(control.name));
    for (const [name, field] of this.producerFields) if (!shown.some(control => control.name === name)) { field.root.remove(); this.producerFields.delete(name); }
    for (const control of shown) {
      const spec = { ...control, enabled: false };
      let field = this.producerFields.get(control.name);
      if (!field) { field = new Field(`producer-${this.edit}`, spec, { commit: () => 0 }); this.producerFields.set(control.name, field); }
      else field.update(spec);
      if (field.root.parentElement !== this.producerForm) this.producerForm.append(field.root);
    }
    this.producerForm.hidden = shown.length === 0;
    const problem = producer ? editorProblem(producer) : "";
    if (this.producerError.textContent !== problem) this.producerError.textContent = problem;
    assign(this.producerError, "hidden", !problem);
    this.producerDrawn.hidden = editors.length === 0;
    // One label column down the page (v2 _share_label_column), measured when its words change: the forms'
    // labels, and the room the producer's editors keep in it. Measured now, before the labels are fitted to it
    // (elide.ts, after this update): fitted to the column of the rows before, a new label would stand cut until
    // the next frame laid it out again.
    const floor = this.producerEditors.labelFloor();
    const labels = [floor, ...[...this.body.querySelectorAll<HTMLElement>(".form .field-label, .label-column")].map(wholeText)].join("|");
    if (labels !== this.labels) { this.labels = labels; shareLabelColumn(this.body, floor); }
  }
}
