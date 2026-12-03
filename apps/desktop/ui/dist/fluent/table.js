import { element, setText, setTitle, token } from "./dom.js";
import { fontOf, measurer } from "./elide.js";
/** FluentTableView over rows the owner holds whole (a few hundred at most): a header row that stays at the top,
 * a hairline under each row, numbers set right in tabular digits, the columns as wide as they declare and the rows
 * one height (a control's, when a column holds controls), whatever they hold or is typed into them.  A column is
 * text, typed text (`commit`), or a control the owner keeps in its cell (`control`: a combo, a check combo, a
 * switch).  A click picks a row (`chosen`); a click on the picked row's typed cell, a double click, Enter or
 * typing types into it -- Enter or leaving commits, Escape cancels, Tab moves to the next typed cell; up and down
 * pick the next row.  `classes` marks a row (muted, a block's, a child's).
 * The data editor's DataTable (a host-held slice, virtual) and the Pulse Editor's value table (pulse/pages.ts
 * ConfigPage) are the same control drawn twice more; they are to move onto this one. */
export class TableView {
    columns;
    keyOf;
    classes;
    root = element("div", "table-view card bordered");
    head = element("div", "table-row head");
    rows = new Map();
    order = [];
    picked = null;
    editing = null;
    live = true;
    chosen = () => { };
    /** A row's data attributes (`data-*`), for what finds the row by them (a page's delegated clicks, its focus). */
    data = () => ({});
    /** The words the column widths were measured for (laid out again only when a header's words change). */
    measured = "";
    constructor(columns, keyOf, classes = () => ({})) {
        this.columns = columns;
        this.keyOf = keyOf;
        this.classes = classes;
        this.root.tabIndex = 0;
        this.root.classList.toggle("controls", columns.some(column => column.control));
        this.root.append(this.head);
        this.root.addEventListener("keydown", event => this.key(event));
        // Measured in the table's own font, once it is laid out (and again if the window's scale changes it).
        new ResizeObserver(() => this.layout()).observe(this.root);
        this.titles();
    }
    /** Column words again (a unit changed): the columns are measured again for them. */
    titles(words = {}) {
        let changed = false;
        for (const column of this.columns)
            if (words[column.key] && words[column.key] !== column.title) {
                column.title = words[column.key];
                changed = true;
            }
        if (changed || !this.head.children.length) {
            this.head.replaceChildren(...this.columns.map(column => element("span", `table-cell${column.left ? " left" : ""}`, column.title)));
            for (const entry of this.rows.values())
                this.fill(entry, false);
        }
        this.layout();
    }
    /** The grid's columns from their declarations: header and `fit` measured (the header in its semibold), or the
     * declared `width`, plus the cell's padding; `grow` shares the room beyond. */
    layout() {
        if (!this.root.isConnected)
            return;
        const style = getComputedStyle(this.root), font = fontOf(style);
        const key = `${font}|${token("--table-cell-pad")}|${this.columns.map(column => column.title).join("\u0001")}`;
        if (key === this.measured)
            return;
        this.measured = key;
        const body = measurer(font), heading = measurer(font.replace(/^(\S+) (\S+)/, `$1 ${style.getPropertyValue("--heading-weight").trim() || "600"}`));
        const chrome = `2 * var(--table-cell-pad)`;
        this.root.style.gridTemplateColumns = this.columns.map(column => {
            const words = Math.ceil(Math.max(heading(column.title), column.fit ? body(column.fit) : 0));
            const least = column.width ? `max(${column.width}, calc(${words}px + ${chrome}))` : `calc(${words}px + ${chrome})`;
            return column.grow ? `minmax(${least}, ${column.grow}fr)` : least;
        }).join(" ");
    }
    set disabled(disabled) {
        this.live = !disabled;
        this.root.classList.toggle("disabled", disabled);
        if (disabled)
            this.editing?.input.blur();
    }
    get current() { return this.picked; }
    setRows(rows, picked) {
        this.layout();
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
        const node = element("div", "table-row");
        const cells = new Map();
        for (const column of this.columns) {
            const cell = element("span", `table-cell${column.left ? " left" : ""}${column.control ? " control" : ""}`);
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
        for (const [name, value] of Object.entries(this.data(entry.row)))
            if (entry.node.dataset[name] !== value)
                entry.node.dataset[name] = value;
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
