import { element, setText, setTitle, token } from "./dom.js";
import { fontOf, measurer } from "./elide.js";

/** A column: its words, its text (a typed one: what its editor starts from, and what it does with the text typed),
 * its marked-up words (`markup`: words with sub- and superscripts or a formula, laid out as a text cell's words --
 * the same padding, its capitals on the row's middle --, set again only when they change), or a control the owner
 * keeps in the cell (`control`, told the cell is new the first time; a cell an edge of air above and below it).  Its width is declared,
 * never taken from what it holds now: as wide as its header and `fit` (the widest text it shows, e.g. "-32768") or
 * `width` (a CSS length, for a control), and `grow` its share of the table's room beyond that.  So a value with more
 * digits, a cell being typed into or a control's words never move a column; a text wider than its column ends in
 * an ellipsis, whole in its tooltip. */
export type TableColumn<R> = {
  key: string; title: string; left?: boolean; text?(row: R): string; markup?(row: R): string; draft?(row: R): string; commit?(row: R, text: string): void; editable?(row: R): boolean;
  control?(row: R, cell: HTMLElement, fresh: boolean): void; tip?(row: R): string;
  fit?: string; width?: string; grow?: number;
};
type TableRow<R> = { node: HTMLDivElement; cells: Map<string, HTMLElement>; row: R };

/** FluentTableView over rows the owner holds whole (a few hundred at most): a header row that stays at the top,
 * a hairline under each row, numbers set right in tabular digits, the columns as wide as they declare and the rows
 * one height (a control's, when a column holds controls), whatever they hold or is typed into them.  A column is
 * text, typed text (`commit`), or a control the owner keeps in its cell (`control`: a combo, a check combo, a
 * switch).  A click picks a row (`chosen`); a click on the picked row's typed cell, a double click, Enter or
 * typing types into it -- Enter or leaving commits, Escape cancels, Tab moves to the next typed cell; up and down
 * pick the next row.  `classes` marks a row (muted, a block's, a child's).
 * The data editor's DataTable (a host-held slice, virtual) and the Pulse Editor's value table (pulse/pages.ts
 * ConfigPage) are the same control drawn twice more; they are to move onto this one. */
export class TableView<R> {
  readonly root = element("div", "table-view card bordered");
  private head = element("div", "table-row head");
  private rows = new Map<string, TableRow<R>>();
  private order: string[] = [];
  private picked: string | null = null;
  /** The cell typed into, and how it ends (called, not left to a blur: an editor that never had the focus -- a
   * window in the background -- fires none, and was left standing in its cell). */
  private editing: { key: string; column: string; input: HTMLInputElement; finish: (keep: boolean, next: string | null) => void } | null = null;
  private live = true;
  chosen: (key: string) => void = () => {};
  /** A row's data attributes (`data-*`), for what finds the row by them (a page's delegated clicks, its focus). */
  data: (row: R) => Record<string, string> = () => ({});

  /** The words the column widths were measured for (laid out again only when a header's words change). */
  private measured = "";

  constructor(private columns: TableColumn<R>[], private keyOf: (row: R) => string, private classes: (row: R) => Record<string, boolean> = () => ({})) {
    this.root.tabIndex = 0;
    // A table that holds controls or is typed into: every row a control high and an edge above and below it, so a
    // cell's editor -- fluent's own LineEdit -- stands in the row as it stands anywhere else.
    this.root.classList.toggle("controls", columns.some(column => column.control || column.commit));
    this.root.append(this.head);
    this.root.addEventListener("keydown", event => this.key(event));
    // Measured in the table's own font, once it is laid out (and again if the window's scale changes it).
    new ResizeObserver(() => this.layout()).observe(this.root);
    this.titles();
  }

  /** Column words again (a unit changed): the columns are measured again for them. */
  titles(words: Record<string, string> = {}): void {
    let changed = false;
    for (const column of this.columns) if (words[column.key] && words[column.key] !== column.title) { column.title = words[column.key]!; changed = true; }
    if (changed || !this.head.children.length) {
      this.head.replaceChildren(...this.columns.map(column => element("span", `table-cell${column.left ? " left" : ""}`, column.title)));
      for (const entry of this.rows.values()) this.fill(entry, false);
    }
    this.layout();
  }

  /** The grid's columns from their declarations: header and `fit` measured (the header in its semibold), or the
   * declared `width`, plus the cell's padding; `grow` shares the room beyond. */
  private layout(): void {
    if (!this.root.isConnected) return;
    const style = getComputedStyle(this.root), font = fontOf(style);
    const key = `${font}|${token("--table-cell-pad")}|${this.columns.map(column => column.title).join("\u0001")}`;
    if (key === this.measured) return;
    this.measured = key;
    const body = measurer(font), heading = measurer(font.replace(/^(\S+) (\S+)/, `$1 ${style.getPropertyValue("--heading-weight").trim() || "600"}`));
    const chrome = `2 * var(--table-cell-pad)`;
    this.root.style.gridTemplateColumns = this.columns.map(column => {
      const words = Math.ceil(Math.max(heading(column.title), column.fit ? body(column.fit) : 0));
      const least = column.width ? `max(${column.width}, calc(${words}px + ${chrome}))` : `calc(${words}px + ${chrome})`;
      return column.grow ? `minmax(${least}, ${column.grow}fr)` : least;
    }).join(" ");
  }

  set disabled(disabled: boolean) {
    this.live = !disabled;
    this.root.classList.toggle("disabled", disabled);
    if (disabled) this.editing?.finish(true, null);
  }

  get current(): string | null { return this.picked; }

  setRows(rows: readonly R[], picked: string | null): void {
    this.layout();
    const order = rows.map(this.keyOf);
    for (const key of [...this.rows.keys()]) if (!order.includes(key)) { this.rows.get(key)!.node.remove(); this.rows.delete(key); }
    for (const item of rows) {
      const key = this.keyOf(item);
      let entry = this.rows.get(key);
      const fresh = !entry;
      if (!entry) { entry = this.make(key, item); this.rows.set(key, entry); }
      entry.row = item;
      this.fill(entry, fresh);
    }
    if (order.join("\u0001") !== this.order.join("\u0001")) {
      this.order = order;
      this.root.replaceChildren(this.head, ...order.map(key => this.rows.get(key)!.node));
    }
    this.pick(picked && order.includes(picked) ? picked : null, false);
  }

  pick(key: string | null, reveal = true): void {
    this.picked = key;
    for (const [at, entry] of this.rows) entry.node.classList.toggle("selected", at === key);
    if (reveal && key !== null) this.rows.get(key)?.node.scrollIntoView({ block: "nearest" });
  }

  private make(key: string, item: R): TableRow<R> {
    const node = element("div", "table-row");
    const cells = new Map<string, HTMLElement>();
    for (const column of this.columns) {
      const cell = element("span", `table-cell${column.left ? " left" : ""}${column.control ? " control" : ""}`);
      cell.dataset.column = column.key;
      cells.set(column.key, cell);
      node.append(cell);
    }
    node.addEventListener("pointerdown", event => {
      if (event.button !== 0 || (event.target as Element).closest("input, button, select")) return;
      const column = (event.target as HTMLElement).closest<HTMLElement>("[data-column]")?.dataset.column;
      const again = this.picked === key;
      this.root.focus({ preventScroll: true });
      if (!again) { this.pick(key, false); this.chosen(key); return; }
      if (column) setTimeout(() => this.edit(key, column, null));
    });
    node.addEventListener("dblclick", event => {
      const column = (event.target as HTMLElement).closest<HTMLElement>("[data-column]")?.dataset.column;
      if (column) this.edit(key, column, null);
    });
    return { node, cells, row: item };
  }

  private fill(entry: TableRow<R>, fresh: boolean): void {
    for (const [name, on] of Object.entries(this.classes(entry.row))) entry.node.classList.toggle(name, on);
    for (const [name, value] of Object.entries(this.data(entry.row))) if (entry.node.dataset[name] !== value) entry.node.dataset[name] = value;
    for (const column of this.columns) {
      const cell = entry.cells.get(column.key)!;
      if (column.tip) setTitle(cell, column.tip(entry.row));
      if (column.control) { column.control(entry.row, cell, fresh); continue; }
      if (column.markup) { const markup = column.markup(entry.row); if (cell.dataset.markup !== markup) { cell.dataset.markup = markup; cell.innerHTML = markup; } continue; }
      if (this.editing?.key === this.keyOf(entry.row) && this.editing.column === column.key) continue;
      setText(cell, column.text?.(entry.row) ?? "");
    }
  }

  private typed(column: TableColumn<R>, row: R): boolean { return Boolean(column.commit && column.text && !column.control && (column.editable?.(row) ?? true)); }

  /** One cell typed into: fluent's LineEdit (the plain `input`, its height, padding and cap-lift untouched) in the
   * cell, the cell's padding (`.editing`) giving way so the typed text stands where the shown text stood. */
  private edit(key: string, name: string, typed: string | null): void {
    const entry = this.rows.get(key), column = this.columns.find(item => item.key === name), cell = entry?.cells.get(name);
    if (!entry || !column || !cell || !this.live || !this.typed(column, entry.row)) return;
    this.editing?.finish(true, null);
    if (this.picked !== key) { this.pick(key); this.chosen(key); }
    const draft = (row: R): string => column.draft?.(row) ?? column.text!(row);
    const input = element("input");
    input.type = "text";
    input.spellcheck = false;
    input.value = typed ?? draft(entry.row);
    cell.replaceChildren(input);
    cell.classList.add("editing");
    let done = false;
    const finish = (keep: boolean, next: string | null): void => {
      if (done) return;
      done = true;
      this.editing = null;
      // The table keeps the keyboard when its editor had it (Enter, Escape, Tab, a click away inside the window).
      const focused = document.activeElement === input;
      const text = input.value.trim(), row = this.rows.get(key)?.row ?? entry.row;
      cell.classList.remove("editing");
      cell.textContent = column.text!(row);
      if (keep && text !== draft(row)) column.commit!(row, text);
      if (focused) this.root.focus({ preventScroll: true });
      if (next) setTimeout(() => this.edit(key, next, null));
    };
    this.editing = { key, column: name, input, finish };
    input.addEventListener("keydown", event => {
      event.stopPropagation();
      if (event.key === "Enter") { event.preventDefault(); finish(true, null); }
      else if (event.key === "Escape") { event.preventDefault(); finish(false, null); }
      else if (event.key === "Tab") {
        event.preventDefault();
        const typed = this.columns.filter(item => this.typed(item, entry.row)).map(item => item.key);
        finish(true, typed[(typed.indexOf(name) + (event.shiftKey ? -1 : 1) + typed.length) % typed.length] ?? null);
      }
    });
    input.addEventListener("blur", () => finish(true, null));
    input.focus();
    if (typed === null) input.select();
  }

  private key(event: KeyboardEvent): void {
    if (this.editing || this.picked === null || (event.target as Element).closest("input, button, select")) return;
    const at = this.order.indexOf(this.picked);
    const first = this.columns.find(column => this.typed(column, this.rows.get(this.picked!)!.row))?.key;
    if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      const next = this.order[Math.min(this.order.length - 1, Math.max(0, at + (event.key === "ArrowDown" ? 1 : -1)))];
      if (next !== undefined && next !== this.picked) { this.pick(next); this.chosen(next); }
    } else if ((event.key === "Enter" || event.key === "F2") && first) { event.preventDefault(); this.edit(this.picked, first, null); }
    else if (/^[0-9.\-]$/.test(event.key) && !event.ctrlKey && !event.altKey && first) { event.preventDefault(); this.edit(this.picked, first, event.key); }
  }
}

