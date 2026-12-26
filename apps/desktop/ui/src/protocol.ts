// The wire: commands the window sends on the bus and the accepted state it
// is told.  Every UI action is one of these commands; the window keeps no
// state of its own beyond drafts, focus and which page it shows.
import type { LogicRow } from "./workbench.js";
import type { FieldSpec } from "./fluent/index.js";
export type { Value } from "./fluent/index.js";

/** Backend transform: the UI reads only its normalized hit-test rectangle. */
export type Axis = Readonly<{ bounds: readonly [number, number, number, number]; [key: string]: unknown }>;
/** A panel setting: a form field and the configure group it belongs to. */
/** `bound`: where a live panel's Window (its binding's row) stands among the display rows. */
export type Control = FieldSpec & { section: "binding" | "semantic" | "display" | "board"; bound?: boolean };
export type Signal = { id: string; label: string; available: boolean; reason?: string };
/** A plot kind as the plotting owner states it: `board` its place among the kinds a board
 * offers for a new panel (null: none adds it), `overlay` whether a panel of it is drawn with
 * a chosen judgement, `default_window` the shots a new panel of it reads. */
export type PlotKind = { id: string; label: string; board?: number | null; overlay?: boolean; default_window?: number };
/** The kinds a board offers, in the order the plotting owner gives them (the live board's and the Figure Viewer's). */
export const boardKinds = (kinds: readonly PlotKind[]): PlotKind[] =>
  kinds.filter(kind => typeof kind.board === "number").sort((left, right) => left.board! - right.board!);
export type Panel = {
  id: string;
  title: string;
  kind: string;
  focus: number | null;
  binding?: { signal: string; window: number };
  source_signal?: string;
  /** What the card calls the panel when it is not its id (a viewer's own panel-<k>). */
  caption_id?: string;
  structure?: [string, number][][];
  axes?: Axis[];
  fit?: { selected: string | null; expression: string; configuration: Record<string, unknown>; error?: string; unavailable?: string };
  /** What only its card's Setting needs: its fields, the size presets it offers (zlc_plot PANEL_PRESETS)
   * and the models it can be fitted with. */
  form?: { controls?: Control[]; size_choices?: string[]; models?: { key: string; label: string; parameters?: [string, string][] }[] };
  error?: string;
  message?: string;
  authoring_pending?: boolean;
  target_request?: number | null;
  frame?: { width: number; height: number; sequence: number };
  /** Authored logical dimensions for an empty panel, before a raster exists. */
  display_size?: { width: number; height: number };
  /** The size preset the panel draws at. */
  size?: string | null;
  /** A point review's candidates: id, label, x, y on the image's axes, and where each
   * stands on the picture (canvas fractions, null before it is drawn). */
  review?: { node: string; points: [string, string, number, number, number | null, number | null][] };
};
export type State = {
  type: "state";
  request?: number;
  document?: { path: string; title: string };
  panels?: Panel[];
  signals?: Signal[];
  plot_kinds?: PlotKind[];
  acquisition?: { state: "idle" | "starting" | "running" | "stopping" | "stopped" | "error"; produced?: number; error?: string };
  /** The Figure Viewer's own document: the opened archive, its panels and the Data it offers. */
  viewer?: { document: { path: string; title: string }; panels: Panel[]; signals: Signal[]; plot_kinds?: PlotKind[]; error?: string | null;
    /** Its processors' rows (the same as a Logic page's), and the types its chooser offers. */
    logic?: LogicRow[]; processor_types?: { type_id: string; label: string; description: string }[] };
  /** Its Figure's record (info pane tabs and Flow); sent only when it changes. */
  record?: { info?: unknown; flow?: unknown };
  error?: string;
  busy?: boolean;
  message?: string;
  [section: string]: unknown;
};
export type Frame = { type: "frame"; mapping: string | number; slot: number; panel: string; sequence: number; width: number; height: number };
export type MapInfo = { type: "shared-rgba-map"; mapping: string | number; slot: number; panel: string; width: number; height: number; stride: number; byte_length: number };
export type Command = { action: string; panel?: string; [key: string]: unknown };
export type Send = (command: Command, feedback?: string) => number;
export type { FieldSpec };

type SharedEvent = { additionalData: MapInfo | string; getBuffer(): ArrayBuffer };
type WebView = {
  addEventListener(type: "message", callback: (event: { data: unknown }) => void): void;
  addEventListener(type: "sharedbufferreceived", callback: (event: SharedEvent) => void): void;
  releaseBuffer(buffer: ArrayBuffer): void;
};
declare global {
  interface Window { ipc?: { postMessage(message: string): void }; chrome?: { webview?: WebView } }
}

