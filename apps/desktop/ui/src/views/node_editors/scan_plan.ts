// The Seamless Scan's plan (v2 ScanPlanEditor): one row per axis, outermost
// first -- the knob (a port of the pulse, its API or a device, or a manual
// axis's name), then its values as an independent Range bank (from, to,
// points) or Values list, their unit, which of the two it plays, and its ×.
// Every row is a line of one column set, so from, to, points, the unit,
// Range|Values and × stand at one x on every row; under a row, what its knob
// plays where its grid moves what was written.  Under the rows, what the
// plan is or why it cannot be read; then the pulse's API values this run
// sets.  The model (scan/editor.py) offers the knobs, says what the plan
// amounts to and words the API values; this editor writes `plan` (the axes
// as the JSON document) and `api_values` (only what differs from the pulse,
// in the pulse's units whatever spelling a box is read in; re-read against
// the pulse when the model says that changes it).  An axis added, or its knob
// first selected, starts as a narrow sweep around where the knob stands (firstSweep);
// revisiting a knob in this editor restores its independent input banks.
// it, and an API value first shown, is read in the unit that shows it between
// 1 and 1000 (defaultUnit).  A unit picked converts a
// displayed quantity and keeps a number the operator wrote: an axis's values
// and an API override keep their digits, read in the new unit; an API box
// still at the pulse's own number is that number re-read in it.
import { Field, Segmented, SpinBox, TreeCombo, switchButton, setChecked, alignUnitPickers, button, choiceTree, defaultUnit, element, sectionTitle, setText, shifted, unitTree, type FieldSpec, type Value } from "../../fluent/index.js";
import type { EditorFacts, LogicRow } from "../../workbench.js";
import type { DraftEdit, NodeEditor } from "./index.js";

/** `units`: the spellings an axis on the port may be authored in, each with
 * its decade against the port's unit, or null where no decimal shift reaches
 * it (a device knob's dBm and mW) -- `limits` and `currents` are the port's
 * limits and reading in those, as the device converts them (empty: only its own). */
export type Port = { port: string; label: string; unit: string; lo: number; hi: number; group: string; leaf: string;
  /** Where the knob stands, in its unit (null: nothing says); the grid its owner puts a value on, in its unit
   * (null: any value; the native compiler plays every value on it; `whole`: the whole numbers a code, a count
   * or an int field takes); the family its owner shows it in. */
  current: number | null; grid: { step: number; ties: string; whole: boolean } | null; display_unit: string | null;
  units: [symbol: string, decade: number | null][]; limits: Record<string, [number, number]>; currents: Record<string, number>;
  /** The family each spelling belongs to (its unit picker's trunks). */
  families: Record<string, string> };
/** `problem`: why the value the draft holds cannot be applied (a fraction for a count), shown under its box. */
type ApiField = { name: string; label: string; kind: "integer" | "number"; unit: string; units: [symbol: string, decade: number][]; families: Record<string, string>;
  description: string; minimum: number | null; maximum: number | null; authored: number; value: number; unavailable_reason: string; problem: string };
export type Facts = EditorFacts & {
  families: { pulse: string; api: string; device: string; manual: string };
  host_advanced: string[];
  ports: Port[];
  withheld: Record<string, string>;
  /** The plan's ports nobody offers now, with their owner and name. */
  unoffered: Record<string, { group: string; leaf: string }>;
  /** Which lent devices could not be read, and why; their knobs are not offered. */
  unread?: string;
  summary: string;
  rows: Axis[];
  axis_facts: AxisFacts[];
  plan_source: string;
  problem: string;
  api: { fields: ApiField[]; overrides: [string, number][]; parked: { name: string; text: string; problem: boolean }[]; note: string;
    /** The api_values text re-read against this pulse, when that changes it. */
    tidy: string | null } | null;
};
/** One axis as the plan document writes it: both input banks, and which one plays. */
type Range = { start: number; stop: number; count: number };
/** What plays, as its ends and count (the native preview's facts, never the whole bank). */
type Ends = { first: number | null; last: number | null; count: number };
/** What an axis plays on its knob's domain: its ends and count; of the points written, how many
 * the knob moved (onto its grid, or back within its bounds); how many distinct values play. */
type Played = Ends & { written: number; moved: number; distinct: number };
/** A linked parameter's formula evaluated on what its axis plays, or why it cannot be. */
type LinkFacts = Played & { port: string; problem: string };
type AxisFacts = { port: string; range_uniform: boolean; mode: string; value_text: string; active_bounds: [number, number] | null; values_bounds: [number, number] | null;
  played?: Played | null; links?: LinkFacts[] };
type Linked = { port: string; values: number[]; unit: string; mode: "formula"; value_text: string; formula: string };
type Axis = { port: string; values: number[]; range?: Range; coordinate_of?: string | null; unit: string; mode: "range" | "values"; value_text: string; link_enabled?: boolean; links?: Linked[] };
type AxisMemory = { entry: Axis; steps: [number | null, number | null, number | null]; nativeUnit: string | null; grid: number | null };
const copyAxis = (entry: Axis): Axis => ({ ...entry, values: [...entry.values], ...(entry.range ? { range: { ...entry.range } } : {}), ...(entry.links ? { links: entry.links.map(link => ({ ...link, values: [...link.values] })) } : {}) });

/** The word a manual axis carries in the label column: a hand moves it. */
const BY_HAND = "By hand";

/** The UI authors a range; the native compiler alone expands its numbers. */
function rangeBank(start: number, stop: number, count: number): Pick<Axis, "values" | "range"> {
  return { values: [], range: { start, stop, count } };
}

/** `value` + `step` in decimal, each as its shortest spelling: 80 − 0.1 is 79.9, never 79.90000000000001. */
function decimalSum(value: number, step: number): number {
  const [a, at] = decimalParts(value), [b, bt] = decimalParts(step), last = Math.min(at, bt);
  return Number(`${a * 10n ** BigInt(at - last) + b * 10n ** BigInt(bt - last)}e${last}`);
}

/** A number's shortest spelling as whole digits and a power of ten: 0.02 is 2 and -2. */
function decimalParts(number: number): [bigint, number] {
  const [mantissa = "0", exponent = "0"] = String(number).split("e");
  const [whole = "0", fraction = ""] = mantissa.split(".");
  return [BigInt(whole + fraction), Number(exponent) - fraction.length];
}

/** `value` on a grid of `step`, in decimal: the nearest grid point, a value halfway between two going
 * away from zero, or to the even one where the grid's `ties` says "even" -- the native quantizer's
 * rule, as the knob's `grid` states it (10.01 on a grid of 0.02 is 10.02). */
function onGrid(value: number, step: number, ties: string): number {
  const [a, at] = decimalParts(value), [b, bt] = decimalParts(step), last = Math.min(at, bt);
  const magnitude = (a < 0n ? -a : a) * 10n ** BigInt(at - last), size = b * 10n ** BigInt(bt - last);
  let steps = magnitude / size;
  const twice = 2n * (magnitude - steps * size);
  if (twice > size || (twice === size && (ties !== "even" || steps % 2n === 1n))) steps += 1n;
  return decimalTimes(step, Number(a < 0n ? -steps : steps));
}

/** `value` times a whole `count`, in decimal: 3 times 0.02 is 0.06. */
function decimalTimes(value: number, count: number): number {
  const [digits, exponent] = decimalParts(value);
  return Number(`${digits * BigInt(count)}e${exponent}`);
}

/** The port's reading and limits in `symbol`: a decimal shift on its ladder, else the device's conversion. */
function inSpelling(port: Port, symbol: string): { current: number | null; bounds: [number | null, number | null] } {
  const decade = symbol === port.unit ? 0 : port.units.find(([name]) => name === symbol)?.[1];
  if (typeof decade === "number") return { current: port.current === null ? null : shifted(port.current, -decade), bounds: [shifted(port.lo, -decade), shifted(port.hi, -decade)] };
  return { current: port.currents[symbol] ?? null, bounds: port.limits[symbol] ?? [null, null] };
}

/** The knob's grid step read in `symbol` (a decimal shift of its unit), or null: no grid, or a
 * spelling no shift reaches (a step is a difference; a power read as a level has none). */
function gridStep(port: Port, symbol: string): number | null {
  const decade = symbol === port.unit ? 0 : port.units.find(([name]) => name === symbol)?.[1];
  return port.grid && typeof decade === "number" ? shifted(port.grid.step, -decade) : null;
}

/** How far a first sweep reaches either side of where the knob stands, and in how many points. */
const SWEEP_SPREAD = 0.1, SWEEP_POINTS = 5;

/** A knob's first sweep, when an axis is added or its knob changed: in the unit `defaultUnit` picks
 * from where it stands (in the family its owner shows it in), from 0.1 below to 0.1 above that
 * in it in five points, inside its limits.  On a grid it is centred on the grid point nearest where
 * the knob stands and its points stand a whole number of grid steps apart, the nearest to those five
 * points' spacing, so none is moved (10 µs on a 20 ns clock: 9.88 … 10.12 µs, 60 ns apart; 10.01 µs:
 * 9.9 … 10.14 µs about 10.02); a grid coarser than that spacing sweeps one grid point a value,
 * one step below to one above (a count 1, a 20 ns clock in ns 20 ns).  A knob that says nowhere it
 * stands is one point, at its lower limit: never its whole range. */
export function firstSweep(port: Port): Pick<Axis, "unit" | "values" | "range"> {
  const family = (symbol: string): string => port.families[symbol] ?? symbol;
  const own = port.display_unit && port.units.some(([symbol]) => symbol === port.display_unit) ? port.display_unit : port.unit;
  const unit = defaultUnit(own, port.units.filter(([symbol]) => family(symbol) === family(own)).map(([symbol]) => {
    const { current, bounds: [low, high] } = inSpelling(port, symbol);
    return { symbol, value: current, low, high };
  }), Boolean(port.grid?.whole));
  const { current, bounds: [low, high] } = inSpelling(port, unit);
  const inside = (value: number): number => Math.min(high ?? Infinity, Math.max(low ?? -Infinity, value));
  if (current === null) return { unit, ...rangeBank(low ?? high ?? 0, low ?? high ?? 0, 1) };
  const step = gridStep(port, unit), spacing = 2 * SWEEP_SPREAD / (SWEEP_POINTS - 1);
  if (step !== null) {
    // Centred on the grid point where the knob stands nearest, so every point is on the grid.
    const centre = onGrid(current, step, port.grid!.ties);
    const apart = decimalTimes(step, Math.max(1, Math.round(spacing / step)));
    const reach = step > spacing ? 1 : (SWEEP_POINTS - 1) / 2;
    const points: number[] = [];
    for (let offset = -reach; offset <= reach; offset++) {
      const value = decimalSum(centre, decimalTimes(apart, offset));
      if ((low === null || value >= low) && (high === null || value <= high)) points.push(value);
    }
    if (points.length < 2) return { unit, ...rangeBank(inside(centre), inside(centre), 1) };
    return { unit, ...rangeBank(points[0]!, points[points.length - 1]!, points.length) };
  }
  const from = inside(decimalSum(current, -SWEEP_SPREAD)), to = inside(decimalSum(current, SWEEP_SPREAD));
  if (!(from < to)) return { unit, ...rangeBank(inside(current), inside(current), 1) };
  return { unit, ...rangeBank(from, to, SWEEP_POINTS) };
}

/** A spin box for one end or the count of a Range bank. */
function rangeSpin(label: string, step: () => number, bounds: () => [number | null, number | null], commit: (value: number) => void, decimal = true): SpinBox {
  const holder = element("div");
  const input = element("input");
  input.type = "text";
  input.spellcheck = false;
  input.inputMode = "decimal";
  input.setAttribute("aria-label", label);
  holder.append(input);
  const spin = new SpinBox(holder, input, { step, bounds, commit, decimal });
  input.addEventListener("change", () => {
    const value = Number(input.value.trim());
    const [low, high] = bounds();
    const valid = input.value.trim() !== "" && Number.isFinite(value) && (low === null || value >= low) && (high === null || value <= high);
    input.classList.toggle("invalid", !valid);
    if (valid) commit(value);
  });
  return spin;
}

/** A played number as the operator would write it: no binary noise (0.30000000000000004 is 0.3). */
const spoken = (value: number | null): string => value === null ? "" : String(Number(value.toPrecision(12)));
/** What plays, in two words: "first … last unit" (one point: its value) and "n points". */
function endsText(ends: Ends, unit: string): [span: string, count: string] {
  const suffix = unit && unit !== "1" ? ` ${unit}` : "";
  return ends.count === 1 ? [`${spoken(ends.first)}${suffix}`, "1 point"] : [`${spoken(ends.first)} … ${spoken(ends.last)}${suffix}`, `${ends.count} points`];
}
/** How the knob changed what was written, or "" where it plays as written: points its group's grid
 * made one are played once, "5 points written, 3 distinct values played: 1 … 3" ("1 distinct value
 * played: 2"); values moved onto it, "Plays 1 … 10 (5 points): 3 moved onto the knob's grid". The one
 * wording of an axis's note and a linked parameter's preview; shown, never written back. */
function playedText(played: Played, unit: string): string {
  const [span, count] = endsText(played, unit);
  if (played.count < played.written) {
    const values = played.distinct === 1 ? endsText({ ...played, count: 1 }, unit)[0] : span;
    return `${played.written} points written, ${played.distinct} distinct value${played.distinct === 1 ? "" : "s"} played: ${values}`;
  }
  return played.moved ? `Plays ${span} (${count}): ${played.moved} moved onto the knob's grid` : "";
}
/** How many colours link groups take in turn (--link-group-0 … in tokens.css). */
const LINK_COLOURS = 4;

/** The Values list's tooltip: what it is. */
const LIST_TIP = "Scan these values in the written order";

class AxisRowView {
  readonly kind = element("span", "field-label label-column axis-kind");
  readonly axis: HTMLElement;
  readonly values = element("div", "axis-values");
  readonly unit = element("div", "axis-unit");
  private unitWord = element("span", "unit-word");
  private unitPicker = new TreeCombo(symbol => this.unitPicked(symbol));
  readonly mode = new Segmented(value => this.pickMode(value === "values" ? "values" : "range"));
  readonly remove = button("×", () => this.owner.removeRow(this), "destructive glyph square");
  readonly notes = element("div", "axis-notes");
  private custom = element("p", "note");
  /** What the knob plays, where that is not what was written (playedText). */
  private played = element("p", "note wrap axis-played");
  private combo: TreeCombo | null = null;
  private name: HTMLInputElement | null = null;
  private start: SpinBox;
  private stop: SpinBox;
  private points: SpinBox;
  private list = element("input", "axis-list");
  private bank = element("div", "range-bank");
  entry: Axis;
  private linkLocked = false;
  private linkControls: HTMLElement[] = [];
  private linkedSignature = "";
  private linkedCells: HTMLElement[] = [];
  private linkedUpdates: (() => void)[] = [];
  /** The master's "x": what its linked formulas call this axis, its tooltip what x plays. */
  private badge = linkBadge();
  /** A list nobody's ends describe, kept until a spin is edited. */
  private customValues: number[] | null = null;

  constructor(private owner: ScanPlanEditor, readonly manual: boolean, entry: Axis) {
    this.entry = entry;
    if (manual) {
      this.kind.textContent = BY_HAND;
      const name = element("input", "axis-name");
      name.type = "text";
      name.spellcheck = false;
      name.placeholder = "manual axis name";
      name.addEventListener("change", () => { this.entry = { ...this.entry, port: owner.families.manual + name.value.trim() }; owner.emitPlan(); });
      this.name = name;
      this.axis = name;
    } else {
      this.combo = new TreeCombo(port => this.portChanged(port));
      this.combo.root.classList.add("axis-port");
      this.axis = this.combo.root;
    }
    const bounds = (): [number | null, number | null] => this.bounds();
    this.start = rangeSpin("from", () => 1, bounds, () => this.spinsEdited());
    this.stop = rangeSpin("to", () => 1, bounds, () => this.spinsEdited());
    this.points = rangeSpin("points", () => 1, () => [1, 100_000], () => this.spinsEdited(), false);
    this.points.input.inputMode = "numeric";
    this.bank.append(element("span", "bank-word", "from"), this.start.root, element("span", "bank-word", "to"), this.stop.root,
      element("span", "bank-word", "points"), this.points.root);
    this.list.type = "text";
    this.list.spellcheck = false;
    this.list.placeholder = "1, 3, 5, 6, 11";
    this.list.title = LIST_TIP;
    this.list.addEventListener("change", () => { this.entry = { ...this.entry, value_text: this.list.value }; owner.emitPlan(); });
    this.values.append(this.bank, this.list);
    // ONE picker for both ends: from and to are two ends of one sweep.
    this.unitPicker.root.classList.add("unit-picker");
    this.unitPicker.title = "Read this axis in another unit";
    this.unit.append(this.unitWord, this.unitPicker.root);
    this.mode.setChoices([["range", "Range"], ["values", "Values"]]);
    this.mode.root.title = "Scan a from/to/points range, or the values written";
    this.remove.title = "Remove this axis";
    this.custom.hidden = true;
    this.played.hidden = true;
    this.notes.append(this.custom, this.played);
  }

  get cells(): HTMLElement[] {
    const signature = JSON.stringify([this.entry.link_enabled, (this.entry.links ?? []).map(link => [link.port, link.unit, this.owner.portTree(link.port), this.owner.ports.find(port => port.port === link.port)?.units])]);
    let cells: HTMLElement[];
    if (signature === this.linkedSignature && this.linkedCells.length) {
      this.linkedUpdates.forEach(update => update());
      cells = [this.kind, this.axis, this.values, this.unit, this.mode.root, this.linkedCells[0]!, this.remove, this.notes, ...this.linkedCells.slice(1)];
    } else cells = this.linkedRows(signature);
    this.paintGroup(cells);
    return cells;
  }

  /** The Link switch and, while it is on, one row per linked parameter, which reads as an
   * equation: "↳ knob = f(x) [formula] unit", under it what that formula plays (or why it
   * cannot be evaluated), from the native preview's facts. */
  private linkedRows(signature: string): HTMLElement[] {
    this.linkedSignature = signature;
    this.linkedUpdates = [];
    this.linkControls = [];
    const toggle = switchButton(on => { this.entry.link_enabled = on; if (on && !this.entry.links?.length) this.addLink(); else this.owner.emitPlan(); }, "Link");
    toggle.classList.add("axis-link"); toggle.disabled = this.linkLocked; setChecked(toggle, this.entry.link_enabled === true);
    const cells = [this.kind, this.axis, this.values, this.unit, this.mode.root, toggle, this.remove, this.notes];
    this.linkControls.push(toggle);
    if (this.entry.link_enabled) for (const [index, link] of (this.entry.links ?? []).entries()) {
      // The group's band, beside this row and its preview line.
      const lead = element("span", "linked-lead");
      const param = element("div", "linked-param");
      const picker = new TreeCombo(value => { link.port = value; const port = this.owner.ports.find(p => p.port === value); if (port) link.unit = firstSweep(port).unit; this.owner.emitPlan(); });
      picker.root.classList.add("linked-port"); picker.setTree(this.owner.portTree(link.port), link.port);
      param.append(element("span", "linked-arrow", "↳"), picker.root);
      // A linked parameter is not scanned: it follows this axis by a formula of x.
      const holder = element("div", "linked-values");
      const chip = element("span", "link-chip", "f(x)");
      const input = element("input"); input.type = "text"; input.spellcheck = false;
      input.setAttribute("aria-label", "Linked formula");
      input.placeholder = "x + 6.37";
      input.title = "x is this axis's number; write numeric constants directly";
      input.addEventListener("change", () => { link.formula = input.value; link.mode = "formula"; this.owner.emitPlan(); });
      holder.append(element("span", "linked-eq", "="), chip, input); this.linkControls.push(input);
      const unit = new TreeCombo(value => { link.unit = value; this.owner.emitPlan(); }); unit.root.classList.add("linked-unit");
      const port = this.owner.ports.find(p => p.port === link.port);
      unit.setTree(unitTree((port?.units.length ? port.units : [[link.unit, 0] as const]).map(([symbol]) => ({ value: symbol, label: symbol || "1", group: port?.families[symbol] })), link.unit), link.unit);
      const add = button("+", () => this.addLink(), "quiet glyph square linked-add"); add.title = "Add linked parameter"; add.setAttribute("aria-label", add.title);
      const remove = button("×", () => { this.entry.links!.splice(index, 1); if (!this.entry.links!.length) this.entry.link_enabled = false; this.owner.emitPlan(); }, "destructive glyph square linked-remove"); remove.title = "Remove linked parameter"; remove.setAttribute("aria-label", remove.title);
      const preview = element("p", "note wrap linked-preview");
      const update = (): void => {
        if (document.activeElement !== input) input.value = link.formula ?? "";
        chip.title = `x is ${this.axisLabel()}`;
        // Between an edit and its reading the line keeps what it said, dimmed: nothing under the row comes or goes.
        preview.classList.toggle("stale", this.owner.pending);
        if (this.owner.pending) return;
        const fact = this.owner.currentFacts(this.entry.port)?.links?.[index];
        const known = fact?.port === link.port ? fact : undefined;
        const [span, count] = known ? endsText(known, link.unit) : ["", ""];
        setText(preview, known ? known.problem || playedText(known, link.unit) || `${span} (${count})` : "");
        preview.classList.toggle("problem", Boolean(known?.problem));
      };
      update(); this.linkedUpdates.push(update);
      this.linkControls.push(picker.root, unit.root, add, remove);
      cells.push(lead, param, holder, unit.root, add, remove, preview);
    }
    for (const control of this.linkControls) if ("disabled" in control) (control as HTMLInputElement).disabled = this.linkLocked;
    this.linkedCells = [toggle, ...cells.slice(8)];
    return cells;
  }

  /** The notes under the row -- what the knob plays where that is not what was written, a list
   * no range describes, each linked parameter's line -- from the facts of the plan as written now.
   * Between an edit and its reading each keeps what it said, dimmed (the facts are of the plan
   * before it): nothing under a row comes, goes or moves while the operator writes. */
  showNotes(): void {
    const pending = this.owner.pending;
    for (const note of [this.played, this.custom]) note.classList.toggle("stale", pending);
    if (!pending) {
      const played = this.owner.currentFacts(this.entry.port)?.played;
      setText(this.played, played ? playedText(played, this.entry.unit) : "");
      this.played.hidden = !this.played.textContent;
      setText(this.custom, this.entry.mode !== "values" && this.customValues ? "custom values" : "");
      this.custom.hidden = !this.custom.textContent;
    }
    this.linkedUpdates.forEach(update => update());
  }

  /** The knob as its picker names it (a manual axis: its name). */
  private axisLabel(): string {
    const port = this.port();
    if (port) return port.port.startsWith(this.owner.families.device) ? port.leaf : port.label;
    if (this.manual) return this.entry.port.slice(this.owner.families.manual.length);
    return this.owner.unofferedLeaf(this.entry.port) ?? this.entry.port;
  }

  /** A linked group in its colour (by its place among the plan's groups): a band down the
   * left of the axis and its linked rows, the axis's "x" badge saying what x plays. */
  private paintGroup(cells: HTMLElement[]): void {
    const group = this.entry.link_enabled && this.entry.links?.length ? this.owner.linkGroup(this) : -1;
    this.kind.classList.toggle("link-master", group >= 0);
    this.notes.classList.toggle("in-link", group >= 0);
    if (group < 0) { this.badge.remove(); for (const cell of cells) cell.style.removeProperty("--link"); return; }
    for (const cell of cells) cell.style.setProperty("--link", `var(--link-group-${group % LINK_COLOURS})`);
    if (this.badge.parentElement !== this.kind) this.kind.append(this.badge);
    const played = this.owner.axisFacts(this.entry.port)?.played;
    this.badge.title = `x = ${this.axisLabel()}${played ? ` (${endsText(played, this.entry.unit).join(", ")})` : ""}`;
  }

  private addLink(): void {
    const port = this.owner.unusedPort(); if (!port) { this.owner.emitPlan(); return; }
    (this.entry.links ??= []).push({ port: port.port, values: [0, 1], unit: firstSweep(port).unit, mode: "formula", formula: "x", value_text: "" });
    this.owner.emitPlan();
  }

  get steps(): AxisMemory["steps"] { return [this.start.chosenStep, this.stop.chosenStep, this.points.chosenStep]; }
  set steps(values: AxisMemory["steps"]) {
    for (const [index, spin] of [this.start, this.stop, this.points].entries()) spin.chosenStep = values[index]!;
  }

  private port(): Port | undefined { return this.owner.ports.find(port => port.port === this.entry.port); }

  /** The port's limits, read in the unit the axis is authored in. */
  private bounds(): [number | null, number | null] {
    const port = this.port();
    return port ? inSpelling(port, this.entry.unit).bounds : [null, null];
  }

  /** A box holding a number the limits refuse says so (red, its tooltip the limits): a unit
   * picked keeps the digits written, which the new unit's limits may not admit. */
  private flag(input: HTMLInputElement, values: number[], tip = ""): void {
    const [low, high] = this.bounds();
    const outside = values.some(value => (low !== null && value < low) || (high !== null && value > high));
    input.classList.toggle("invalid", outside);
    input.title = outside ? `Outside the limits: ${low ?? "-∞"} to ${high ?? "∞"} ${this.entry.unit}`.trim() : tip;
  }

  /** Bring the row to its authored axis; the box under the operator's cursor
   * keeps what they are typing. */
  show(entry: Axis): void {
    if (this.entry.port !== entry.port) this.steps = this.owner.recall(entry.port)?.steps ?? [null, null, null];
    if (this.entry.links && entry.links && this.entry.links.length === entry.links.length) {
      entry = { ...entry, links: entry.links.map((link, i) => Object.assign(this.entry.links![i]!, link)) };
    }
    this.entry = entry;
    if (this.combo) this.combo.setTree(this.owner.portTree(entry.port), entry.port);
    if (this.name && document.activeElement !== this.name) this.name.value = entry.port.slice(this.owner.families.manual.length);
    const values = entry.values.length ? entry.values : [0];
    this.customValues = entry.range || entry.values.length < 2 || this.owner.axisFacts(entry.port)?.range_uniform ? null : [...entry.values];
    for (const [spin, value] of [[this.start, entry.range?.start ?? values[0]], [this.stop, entry.range?.stop ?? values[values.length - 1]], [this.points, entry.range?.count ?? (entry.values.length || 1)]] as const) {
      if (document.activeElement !== spin.input) { spin.input.value = String(value); spin.input.classList.remove("invalid"); }
      spin.refresh();
    }
    if (entry.values.length || entry.range) { this.flag(this.start.input, [entry.range?.start ?? values[0]!]); this.flag(this.stop.input, [entry.range?.stop ?? values[values.length - 1]!]); }
    if (document.activeElement !== this.list) this.list.value = entry.value_text;
    const fact = this.owner.axisFacts(entry.port);
    this.flag(this.list, fact?.value_text === entry.value_text ? fact.values_bounds ?? [] : [], LIST_TIP);
    this.showNotes();
    // A unit with other spellings is a picker; one without is a word.
    const port = this.port();
    const offered = port?.units.some(([symbol]) => symbol === entry.unit) ? port.units : [];
    this.unitPicker.setTree(unitTree(offered.map(([symbol]) => ({ value: symbol, label: symbol, group: port!.families[symbol] })), entry.unit), entry.unit);
    this.unitPicker.root.hidden = !offered.length;
    setText(this.unitWord, offered.length || entry.unit === "" || entry.unit === "1" ? "" : entry.unit);
    this.unitWord.hidden = !this.unitWord.textContent;
    this.showMode();
  }

  /** Another spelling for the axis: its values are the operator's and keep their
   * digits (the default sweep too), now read in it, against the port's limits there. */
  private unitPicked(symbol: string): void {
    if (symbol === this.entry.unit) return;
    this.owner.touch();
    this.entry = { ...this.entry, unit: symbol };
    this.show(this.entry);
    this.owner.emitPlan();
  }

  private showMode(): void {
    const values = this.entry.mode === "values";
    this.mode.setCurrent(this.entry.mode);
    this.bank.hidden = values;
    this.list.hidden = !values;
    this.showNotes();
  }

  set locked(locked: boolean) {
    this.linkLocked = locked;
    for (const node of this.linkControls) if ("disabled" in node) (node as HTMLInputElement).disabled = locked;
    for (const node of [this.combo?.root, this.name, this.start.input, this.stop.input, this.points.input, this.list, this.unitPicker.root, this.remove]) if (node) node.disabled = locked;
    this.mode.disabled = locked;
    for (const spin of [this.start, this.stop, this.points]) spin.refresh();
  }

  private pickMode(mode: Axis["mode"]): void {
    if (mode === this.entry.mode) return;
    this.owner.touch();
    this.entry = { ...this.entry, mode };
    this.showMode();
    this.owner.emitPlan();
  }

  /** A knob owns its banks, mode, unit and steps; row position owns none of them. */
  private portChanged(port: string): void {
    if (port === this.entry.port) return;
    this.owner.touch();
    this.owner.remember(this);
    const offered = this.owner.ports.find(item => item.port === port);
    const kept = this.owner.recall(port);
    this.customValues = null;
    this.entry = kept?.entry ?? { port, ...(offered ? firstSweep(offered) : { unit: "", values: [0] }), mode: "range", value_text: "" };
    this.steps = kept?.steps ?? [null, null, null];
    this.show(this.entry);
    this.owner.emitPlan();
  }

  /** An edited spin means the uniform grid the spins describe. */
  private spinsEdited(): void {
    const start = Number(this.start.text), stop = Number(this.stop.text), count = Math.round(Number(this.points.text));
    if (![start, stop, count].every(Number.isFinite) || count < 1) return;
    this.owner.touch();
    this.customValues = null;
    this.entry = { ...this.entry, ...rangeBank(start, stop, count) };
    this.showMode();
    this.owner.emitPlan();
  }
}

/** The group's "x": a lowercase x centred in its disc by its x-height, not by its line
 * (a line centres the em box, which leaves a lowercase letter low). */
function linkBadge(): HTMLElement {
  const badge = element("span", "link-badge");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 100 100");
  svg.setAttribute("aria-hidden", "true");
  const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
  for (const [name, value] of [["x", "50"], ["y", "50"], ["text-anchor", "middle"], ["dominant-baseline", "middle"]] as const) text.setAttribute(name, value);
  text.textContent = "x";
  svg.append(text);
  badge.append(svg);
  return badge;
}

export class ScanPlanEditor implements NodeEditor {
  readonly root = element("div", "node-editor scan-plan");
  private add = button("Add axis", () => this.addRow(false));
  private addManual = button("Add manual axis", () => this.addRow(true));
  private axes = element("div", "scan-axes");
  private unread = element("p", "field-error");
  /** What the plan amounts to ("3 × 5 = 15 points"), or why it cannot be read: one line under
   * the rows, in one place. Between an edit and its reading it keeps what it said, dimmed. */
  private status = element("p", "note wrap plan-status");
  /** The plan text the draft holds now (the facts may be of an earlier one). */
  private draftText: string | null = null;
  /** A row's edit under way, not yet written as `planText` (`touch`). */
  private editing = false;
  private previewSignature = "";
  private apiTitle = sectionTitle("API values");
  private apiForm = element("div", "form api-values");
  private parked = element("div", "api-parked");
  private apiNote = element("p", "note wrap");
  private rows: AxisRowView[] = [];
  private apiFields = new Map<string, Field>();
  private planText: string | null = null;
  private parkedSignature = "";
  /** The spelling each API value is read in: chosen when it is first shown (defaultUnit), then the operator's (FluentUnitPicker). */
  private shownUnits = new Map<string, string>();
  private pickers = "";
  private tidied: string | null = null;
  private facts: Facts | null = null;
  private locked = "";
  private context: string | null = null;
  private lastRevision: number | null = null;
  private axisMemory = new Map<string, AxisMemory>();
  families: Facts["families"] = { pulse: "pulse:param:", api: "api:", device: "device:", manual: "manual:" };
  ports: Port[] = [];

  /** `readOnly`: Panel Edit's Direct producer (v2 `read_only_fields`) -- the
   * same axis rows and what the plan is, without Add axis, the API values or
   * anything written back.  `manual`: whether an axis a hand moves is offered (a program
   * whose every knob it sets itself has none). */
  constructor(private edit: DraftEdit, private readOnly = false, manual = true) {
    this.root.append(sectionTitle("Scan plan", this.add, this.addManual), this.axes, this.unread, this.status,
      this.apiTitle, this.apiForm, this.parked, this.apiNote);
    if (readOnly) for (const node of [this.add, this.addManual, this.apiTitle, this.apiForm, this.parked, this.apiNote]) node.hidden = true;
    this.addManual.hidden ||= !manual;
  }

  /** Editor-local identity, not run identity: a Start or live read changes
   * neither the node's selected pulse nor the devices owning its scan ports. */
  contextKey(row: LogicRow): unknown {
    const sorted = (items: Record<string, unknown> | undefined): unknown => Object.entries(items ?? {}).sort(([a], [b]) => a.localeCompare(b));
    return [row.node_id, row.type_id, row.source_signal, row.values.pulse_template ?? null, sorted(row.device_keys), sorted(row.artifact_inputs),
      this.lastRevision !== null && row.draft_revision < this.lastRevision ? row.draft_revision : null];
  }

  /** Discard only editor memory; the next accepted draft supplies the rows. */
  reset(): void {
    this.axisMemory.clear();
    this.rows = [];
    this.axes.replaceChildren();
    this.planText = null;
    this.editing = false;
    // Another node's plan: what was said of the last one is not kept, dimmed or not.
    setText(this.status, "");
    this.previewSignature = "";
    this.shownUnits.clear();
    this.apiFields.clear();
    this.apiForm.replaceChildren();
    this.pickers = "";
    this.tidied = null;
  }

  remember(view: AxisRowView): void {
    const port = this.ports.find(port => port.port === view.entry.port);
    const previous = this.axisMemory.get(view.entry.port);
    this.axisMemory.set(view.entry.port, { entry: copyAxis(view.entry), steps: [...view.steps],
      nativeUnit: port?.unit ?? previous?.nativeUnit ?? null, grid: port ? port.grid?.step ?? null : previous?.grid ?? null });
  }

  recall(port: string): AxisMemory | undefined {
    const kept = this.axisMemory.get(port), offered = this.ports.find(item => item.port === port);
    if (!kept || (offered && (kept.nativeUnit !== offered.unit || kept.grid !== (offered.grid?.step ?? null)))) return undefined;
    return { ...kept, entry: copyAxis(kept.entry), steps: [...kept.steps] };
  }

  update(row: LogicRow, raw: EditorFacts, locked: string): void {
    // A backward draft revision also identifies a replaced node loaded under
    // the same name. Ordinary edits and run-state pushes preserve the memory.
    const backwards = this.lastRevision !== null && row.draft_revision < this.lastRevision;
    const identity = JSON.stringify(this.contextKey({ ...row, draft_revision: this.lastRevision ?? row.draft_revision }));
    if (identity !== this.context || backwards) { this.reset(); this.context = identity; }
    else for (const view of this.rows) this.remember(view);
    this.lastRevision = row.draft_revision ?? null;
    const facts = raw as Facts;
    const portsChanged = JSON.stringify([facts.ports, facts.withheld]) !== JSON.stringify([this.facts?.ports, this.facts?.withheld]);
    this.facts = facts;
    this.families = facts.families;
    this.ports = facts.ports;
    this.locked = locked;
    const text = String(row.values.plan ?? "");
    this.draftText = text;
    // Native authoring facts are a pure function of this source. Comparing the
    // token avoids serializing long explicit value banks on every status push.
    const preview = facts.plan_source;
    // Draft values can arrive before their asynchronous native preview. An
    // old preview must not replace newer authoring or its focused widgets.
    if (facts.plan_source === text && (text !== this.planText || portsChanged || preview !== this.previewSignature)) {
      this.planText = text;
      this.previewSignature = preview;
      this.reconcileRows(facts.rows.map(copyAxis));
    }
    for (const view of this.rows) this.remember(view);
    this.add.disabled = !facts.ports.length || Boolean(locked);
    this.addManual.disabled = Boolean(locked);
    for (const view of this.rows) view.locked = Boolean(locked);
    setText(this.unread, facts.unread || "");
    this.unread.hidden = !facts.unread;
    this.showStatus();
    for (const view of this.rows) view.showNotes();
    if (!this.readOnly) this.updateApi(row, facts);
  }

  /** Every knob under the thing that owns it (v2 _fill_ports); an authored port the bench
   * no longer offers keeps saying what was authored, never silently another. Closed, the box
   * says the knob under its owner ("api · long_after.duration"). */
  portTree(current: string) {
    const entries = this.ports.map(port => ({ key: port.port, group: port.group, label: port.port.startsWith(this.families.device) ? port.leaf : port.label }));
    const lost = this.facts?.unoffered[current];
    if (lost) entries.push({ key: current, group: lost.group, label: `${lost.leaf} (${current in this.facts!.withheld ? "its bracket is empty" : current.startsWith(this.families.device) ? "unavailable" : "not in this pulse"})` });
    return choiceTree(entries, current, "ports");
  }

  /** Whether the facts are of another plan than the one written now: an edit, or a draft, not read yet. */
  get pending(): boolean { return this.editing || (this.facts !== null && (this.facts.plan_source !== this.planText || this.facts.plan_source !== this.draftText)); }
  /** A row is being edited: until the plan it writes is sent, its notes are of the plan before it. */
  touch(): void { this.editing = true; }

  /** The plan's line: what the reading says, or -- while the plan written now is not read yet -- what it said,
   * dimmed. It holds its line while the plan has rows, said or not. */
  private showStatus(): void {
    const pending = this.pending;
    this.status.classList.toggle("stale", pending);
    if (!pending) {
      const problem = this.facts?.problem ?? "";
      setText(this.status, problem || this.facts?.summary || "");
      this.status.classList.toggle("problem", Boolean(problem));
    }
    this.status.hidden = !this.rows.length && !this.status.textContent;
  }

  axisFacts(port: string): AxisFacts | undefined { return this.facts?.axis_facts.find(axis => axis.port === port); }
  /** An axis's facts while they are of the plan as written now (none between an edit and its preview). */
  currentFacts(port: string): AxisFacts | undefined { return this.facts?.plan_source === this.planText ? this.axisFacts(port) : undefined; }
  unofferedLeaf(port: string): string | undefined { return this.facts?.unoffered[port]?.leaf; }
  /** A linked axis's place among the plan's linked axes: its group's colour. */
  linkGroup(view: AxisRowView): number { return this.rows.filter(row => row.entry.link_enabled && row.entry.links?.length).indexOf(view); }

  /** The rows brought to the plan, kept wherever they can be: a row of the
   * right kind at its position is re-pointed, not rebuilt. */
  private reconcileRows(axes: Axis[]): void {
    const kept: AxisRowView[] = [];
    axes.forEach((axis, index) => {
      const manual = axis.port.startsWith(this.families.manual);
      let view = this.rows[index];
      if (!view || view.manual !== manual) view = new AxisRowView(this, manual, axis);
      view.steps = this.recall(axis.port)?.steps ?? [null, null, null];
      view.show(axis);
      kept.push(view);
    });
    this.rows = kept;
    this.placeRows(kept);
    this.axes.classList.toggle("has-manual", kept.some(view => view.manual));
    this.axes.classList.toggle("has-links", kept.some(view => view.entry.link_enabled));
  }

  /** Leave existing controls mounted: removing a focused input ends its wheel gesture. */
  private placeRows(rows: AxisRowView[]): void {
    const cells = rows.flatMap(view => view.cells), alive = new Set(cells);
    for (const child of [...this.axes.children]) if (!alive.has(child as HTMLElement)) child.remove();
    let cursor = this.axes.firstElementChild;
    for (const cell of cells) {
      if (cell === cursor) cursor = cursor.nextElementSibling;
      else this.axes.insertBefore(cell, cursor);
    }
  }

  unusedPort(): Port | undefined {
    const used = new Set(this.rows.flatMap(view => [view.entry.port, ...(view.entry.links ?? []).map(link => link.port)]));
    return this.ports.find(port => !used.has(port.port));
  }

  private addRow(manual: boolean): void {
    if (manual) {
      const taken = new Set(this.rows.filter(view => view.manual).map(view => view.entry.port.slice(this.families.manual.length)));
      let ordinal = 1;
      while (taken.has(`manual ${ordinal}`)) ordinal++;
      this.rows.push(new AxisRowView(this, true, { port: `${this.families.manual}manual ${ordinal}`, ...rangeBank(0, 1, 3), unit: "", mode: "range", value_text: "" }));
    } else {
      // The first knob the plan does not sweep yet (a port may stand on one axis only).
      const used = new Set(this.rows.map(view => view.entry.port));
      const port = this.unusedPort();
      if (!port) return;
      const kept = this.recall(port.port);
      const view = new AxisRowView(this, false, kept?.entry ?? { port: port.port, ...firstSweep(port), mode: "range", value_text: "" });
      view.steps = kept?.steps ?? [null, null, null];
      this.rows.push(view);
    }
    const added = this.rows[this.rows.length - 1]!;
    added.show(added.entry);
    this.emitPlan();
  }

  removeRow(view: AxisRowView): void {
    this.remember(view);
    this.rows = this.rows.filter(item => item !== view);
    this.emitPlan();
  }

  /** Author the current banks; the native preview returns canonical axis order. */
  emitPlan(): void {
    for (const view of this.rows) this.remember(view);
    const order = this.rows.map(view => view.entry);
    this.placeRows(this.rows);
    this.axes.classList.toggle("has-manual", this.rows.some(view => view.manual));
    this.axes.classList.toggle("has-links", this.rows.some(view => view.entry.link_enabled));
    this.editing = false;
    this.planText = JSON.stringify({ axes: order.map(axis => ({ port: axis.port, unit: axis.unit, values: axis.values, ...(axis.range ? { range: axis.range } : {}), ...(axis.coordinate_of !== undefined ? { coordinate_of: axis.coordinate_of } : {}), mode: axis.mode, value_text: axis.value_text, ...(axis.links || axis.link_enabled ? { link_enabled: axis.link_enabled === true, links: axis.links ?? [] } : {}) })) });
    for (const view of this.rows) view.showNotes();
    this.showStatus();
    this.edit({ plan: this.planText }, "Scan plan");
  }

  // ---------------------------------------------------------- API values
  private updateApi(row: LogicRow, facts: Facts): void {
    const api = facts.api;
    const fields = api?.fields ?? [];
    const shown = Boolean(fields.length || api?.parked.length);
    this.apiTitle.hidden = this.apiForm.hidden = !shown;
    const alive = new Set(fields.map(field => field.name));
    for (const [name, field] of this.apiFields) if (!alive.has(name)) { field.root.remove(); this.apiFields.delete(name); }
    let cursor: Element | null = this.apiForm.firstElementChild;
    for (const item of fields) {
      // First shown, a value is read in the spelling `defaultUnit` picks from the value this run gives it.
      if (!this.shownUnits.has(item.name)) {
        const at = (value: number | null, decade: number): number | null => value === null ? null : shifted(value, -decade);
        this.shownUnits.set(item.name, defaultUnit(item.unit, item.units.map(([symbol, decade]) => ({ symbol, value: at(item.value, decade),
          low: at(item.minimum, decade), high: at(item.maximum, decade) })), item.kind === "integer"));
      }
      // The box holds the pulse's number read in the picked spelling: a shift of its digits.
      const symbol = this.shownSymbol(item), places = this.apiPlaces(item);
      const shown = (value: number | null): number | null => value === null ? null : shifted(value, places);
      const spec: FieldSpec = { name: item.name, label: item.label, kind: item.kind, value: shown(item.value), required: false, allow_none: false,
        unit: symbol, units: item.units.map(([value]) => ({ value, label: value, group: item.families[value] })),
        minimum: shown(item.minimum), maximum: shown(item.maximum), description: item.description,
        unavailable_reason: item.unavailable_reason, problem: item.problem, held: this.locked, inexact: true };
      let field = this.apiFields.get(item.name);
      if (!field) {
        field = new Field(`${row.node_id}-api`, spec, {
          commit: value => this.emitValues({ [item.name]: this.inPulseUnit(item.name, Number(value)) }),
          unit: picked => {
            // What the box holds now (an edit still on its way included): the pulse's own number is
            // re-read in the picked spelling; an override keeps its digits, read in it, so the value
            // it sets in the pulse's unit is the one the box now says.
            const box = this.apiFields.get(item.name)!, written = Number(box.value), held = this.inPulseUnit(item.name, written);
            const own = held === this.facts?.api?.fields.find(field => field.name === item.name)?.authored;
            this.shownUnits.set(item.name, picked);
            if (this.facts) this.updateApi(row, this.facts);
            const shownNow = this.facts?.api?.fields.find(field => field.name === item.name);
            if (!shownNow) return;
            box.respell(own ? shifted(held, this.apiPlaces(shownNow)) : written);
            if (!own) this.emitValues({ [item.name]: this.inPulseUnit(item.name, written) });
          },
        }, false);
        this.apiFields.set(item.name, field);
      } else field.update(spec);
      if (field.root !== cursor) this.apiForm.insertBefore(field.root, cursor); else cursor = cursor.nextElementSibling;
    }
    // The values the draft keeps but this run does not apply, each with its ×.
    const parked = JSON.stringify([api?.parked ?? [], this.locked]);
    if (parked !== this.parkedSignature) this.parked.replaceChildren(...(api?.parked ?? []).map(line => {
      const holder = element("div", "parked-line");
      const words = element("p", line.problem ? "field-error" : "note wrap", line.text);
      const remove = button("×", () => this.removeKept(line.name), "destructive glyph square");
      remove.title = "Remove this kept value from the draft";
      remove.disabled = Boolean(this.locked);
      holder.append(words, remove);
      return holder;
    }));
    this.parkedSignature = parked;
    this.parked.hidden = !shown || !api?.parked.length;
    setText(this.apiNote, shown ? api?.note ?? "" : "");
    this.apiNote.hidden = !this.apiNote.textContent;
    // The rows' pickers as wide as the widest spelling any offers, measured once they are laid out.
    const pickers = JSON.stringify(fields.map(field => field.units));
    if (pickers !== this.pickers) { this.pickers = pickers; requestAnimationFrame(() => alignUnitPickers(this.apiForm)); }
    // What the model re-read against this pulse goes back to the draft once.
    if (api?.tidy != null && !this.locked && api.tidy !== this.tidied) {
      this.tidied = api.tidy;
      this.edit({ api_values: api.tidy }, "API values");
    }
  }

  /** The spelling an API value is read in: the picked one while its unit offers it, else its own. */
  private shownSymbol(item: ApiField): string {
    const symbol = this.shownUnits.get(item.name);
    return symbol !== undefined && item.units.some(([name]) => name === symbol) ? symbol : item.unit;
  }

  /** Decimal places from the pulse's unit to the spelling a box is read in. */
  private apiPlaces(item: ApiField): number {
    return -(item.units.find(([name]) => name === this.shownSymbol(item))?.[1] ?? 0);
  }

  /** A number read in a box, back in the pulse's unit. */
  private inPulseUnit(name: string, value: number): number {
    const item = this.facts?.api?.fields.find(field => field.name === name);
    return item ? shifted(value, -this.apiPlaces(item)) : value;
  }

  /** Only what this run sets differently, and every value kept: a box left at
   * the pulse's own number is no override (it would outrank the next
   * recalibration); a value no free box holds is carried over as written. */
  private emitValues(changed: Record<string, number>): number {
    const api = this.facts?.api;
    if (!api) return 0;
    const free = new Map(api.fields.filter(field => !field.unavailable_reason).map(field => [field.name, field]));
    const boxed = (name: string): number => {
      const field = this.apiFields.get(name);
      return changed[name] ?? (field ? this.inPulseUnit(name, Number(field.value)) : free.get(name)!.value);
    };
    const written = new Map<string, number>();
    for (const [name, value] of api.overrides) {
      if (!free.has(name)) written.set(name, value);
      else if (boxed(name) !== free.get(name)!.authored) written.set(name, boxed(name));
    }
    for (const [name, field] of free) if (!written.has(name) && boxed(name) !== field.authored) written.set(name, boxed(name));
    return this.writeValues(written);
  }

  private removeKept(name: string): void {
    const written = new Map(this.facts?.api?.overrides ?? []);
    if (written.delete(name)) this.writeValues(written);
  }

  private writeValues(written: Map<string, number>): number {
    return this.edit({ api_values: [...written].map(([name, value]) => `${name} = ${value}`).join("\n") }, "API values");
  }
}
