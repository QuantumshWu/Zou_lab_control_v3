// A node's own editor (v2 ui_contributions), drawn from the model its plugin
// answers for the draft (`editor_facts`, PLUGIN_PROTOCOL §2).  An editor is
// chosen by the model's `editor` kind, never by the node type; it holds no
// rule of the node's -- what is offered, derived, kept or wrong is in the
// model -- and writes back only the fields (and files) the model says it
// manages.  A `stack` model stacks several (Occupancy: its calibrations,
// then its post-selection).
import type { PathAsk } from "../../fluent/index.js";
import type { EditorFacts, LogicRow } from "../../workbench.js";
import { DeriveVariablesEditor } from "./derive_variables.js";
import { FrameClaimsEditor } from "./frame_claims.js";
import { PairMatrixEditor } from "./pair_matrix.js";
import { PostSelectionEditor } from "./post_selection.js";
import { ScanPlanEditor } from "./scan_plan.js";

/** A draft patch of managed fields (`edit_node {values}`); `what` names it in
 * the status line.  Returns the request id its accepted state will carry. */
export type DraftEdit = (values: Record<string, unknown>, what: string) => number;

/** What an editor can ask of its page: edit managed fields, edit managed file
 * inputs (`edit_node {artifact_inputs}`), and choose a file in the window's dialog.
 * `readOnly`: the page only shows the draft (v2 `read_only_fields`, Panel Edit's
 * Direct producer), so the editor offers, asks and writes nothing. */
export type EditorHost = {
  edit: DraftEdit;
  editArtifacts(inputs: Record<string, unknown>, what: string): number;
  choose(ask: PathAsk): Promise<string | null>;
  readOnly?: boolean;
};

/** The host of a page that only shows a node's draft: nothing it is asked reaches the draft. */
export const READ_ONLY: EditorHost = { edit: () => 0, editArtifacts: () => 0, choose: async () => null, readOnly: true };

export interface NodeEditor {
  readonly root: HTMLElement;
  /** The row and its model; `locked` is why nothing may be edited now (a
   * running task owns the console), or empty. */
  update(row: LogicRow, facts: EditorFacts, locked: string): void;
  /** Extra identity a model needs even when its managed values did not change. */
  contextKey?(row: LogicRow): unknown;
  /** Explicit accepted replacement/revert discards editor-only authoring memory. */
  reset?(): void;
  /** The room (CSS px) the editor keeps in the label column for words that
   * come and go; the column is never narrower. */
  labelFloor?(): number;
}

const EDITORS: Record<string, (host: EditorHost) => NodeEditor> = {
  scan_plan: host => new ScanPlanEditor(host.edit, Boolean(host.readOnly)),
  pair_matrix: host => new PairMatrixEditor(host.edit),
  derive_variables: host => new DeriveVariablesEditor(host.edit),
  frame_claims: host => new FrameClaimsEditor(host),
  post_selection: host => new PostSelectionEditor(host.edit),
};

/** The editor for a model kind, or null for a kind this UI does not draw
 * (the Edit page then shows the managed fields as plain rows). */
export function nodeEditor(kind: string, host: EditorHost): NodeEditor | null {
  return EDITORS[kind]?.(host) ?? null;
}

/** A node's editor models: its one, or a stack's, in order. */
export function editorModels(facts: EditorFacts | null | undefined): EditorFacts[] {
  return facts?.editor === "stack" ? (facts.editors as EditorFacts[] | undefined) ?? [] : facts ? [facts] : [];
}

/** Each node's last model its plugin answered for the draft as it then stood (by node ID: its
 * type, that draft and its revision), kept across the pages that draw the node (its Edit tab
 * closed and opened again, Panel Edit's producer) while the UI runs; never written anywhere. */
const answered = new Map<string, { type: string; draft: string; revision: number; facts: EditorFacts }>();

/** The draft a node's model is answered from, as its row says it: values, devices, source, files. */
const draftOf = (row: LogicRow): string => JSON.stringify([row.values, row.device_keys, row.source_signal, row.artifact_inputs]);

/** Why a kept model's editors write nothing (nodeModel). */
export const KEPT_LOCK = "Shown from the last editor model of this same draft: read only until the node's plugin answers again";

/** The model a node's editors draw from its row: the row's own; where it has none (its plugin
 * could not answer), the node's last one while the draft is still the one it was answered for
 * (`kept`: drawn locked, KEPT_LOCK, so a model that may be stale never writes); else none, and
 * the fields it would manage are plain rows.  A node of another type under the ID, or one whose
 * draft revision went back (a replacement or a reload under the ID), is another node: its last
 * model goes. */
export function nodeModel(row: LogicRow): { facts: EditorFacts | null; kept: boolean } {
  // A model of an older draft (the draft's own still asked) is not the one kept for this draft.
  const { editor_facts: facts, editor_facts_pending: pending } = row.form;
  if (facts && !pending) answered.set(row.node_id, { type: row.type_id, draft: draftOf(row), revision: row.draft_revision, facts });
  if (facts) return { facts, kept: false };
  let last = answered.get(row.node_id);
  if (last && (last.type !== row.type_id || row.draft_revision < last.revision)) { answered.delete(row.node_id); last = undefined; }
  const kept = last?.draft === draftOf(row);
  return { facts: kept ? last!.facts : null, kept };
}

/** An accepted replacement (Load/New/Clear): any node may be another one, so every kept model goes. */
export function forgetModels(): void { answered.clear(); }

/** Why the node's editor model could not be had for this draft (`editor_facts_error`), as its pages say it. */
export function editorProblem(row: LogicRow): string {
  return row.form.editor_facts_error ? `The editor cannot be drawn: ${row.form.editor_facts_error}` : "";
}

/** The editors a page draws for a node's models: one per model, kept while its
 * kind stays.  The Logic Edit page draws them for editing, the Panel Edit's
 * Direct producer read only (READ_ONLY) -- one implementation of each. */
export class NodeEditors {
  /** Each editor, its model, and the key and the lock it was last drawn with. */
  private drawn: { kind: string; view: NodeEditor; facts: EditorFacts; key: string; locked: string }[] = [];

  constructor(private host: EditorHost) {}

  get length(): number { return this.drawn.length; }
  /** The models an editor draws (a kind this UI does not draw is left to plain rows). */
  get models(): EditorFacts[] { return this.drawn.map(editor => editor.facts); }

  reset(): void { for (const editor of this.drawn) { editor.view.reset?.(); editor.key = ""; } }

  /** Brought to `models`; an editor no model wants leaves the page.  Answers the
   * editors' roots in their models' order, for the page to place. */
  reconcile(models: EditorFacts[]): HTMLElement[] {
    const kept: typeof this.drawn = [];
    models.forEach((model, index) => {
      const editor = this.drawn[index];
      if (editor && editor.kind === model.editor) { editor.facts = model; kept.push(editor); return; }
      const view = nodeEditor(model.editor, this.host);
      if (view) kept.push({ kind: model.editor, view, facts: model, key: "", locked: "" });
    });
    for (const editor of this.drawn) if (!kept.includes(editor)) editor.view.root.remove();
    this.drawn = kept;
    return kept.map(editor => editor.view.root);
  }

  /** Each editor handed the row.  A state push that changes nothing an editor draws costs it
   * nothing: its model, the lock, the node's name and the fields it manages (an edit of another
   * field leaves it as it is).  A model still of an older draft draws nothing where the editor
   * already stands: it would put back what the operator has just changed until the answer comes;
   * standing, it still takes no input under a lock it was not drawn with (a Task taking the console
   * over), and once drawn its own lock takes over.  `kept`: the models are the node's kept ones, of
   * this same draft (nodeModel), and draw at once.  True when any editor drew anew. */
  update(row: LogicRow, locked: string, kept = false): boolean {
    let drew = false;
    for (const editor of this.drawn) {
      const stands = Boolean(row.form.editor_facts_pending && !kept && editor.key);
      editor.view.root.inert = stands && Boolean(locked) && locked !== editor.locked;
      if (stands) continue;
      const fields = editor.facts.manages.map(name => [row.values[name], row.form.controls.find(control => control.name === name)]);
      const key = JSON.stringify([editor.facts, locked, row.node_id, row.type_id, row.name, fields, editor.view.contextKey?.(row)]);
      if (key === editor.key) continue;
      editor.key = key;
      editor.locked = locked;
      editor.view.update(row, editor.facts, locked);
      drew = true;
    }
    return drew;
  }

  /** The room the editors keep in the page's label column (NodeEditor.labelFloor). */
  labelFloor(): number { return Math.max(0, ...this.drawn.map(editor => editor.view.labelFloor?.() ?? 0)); }
}
