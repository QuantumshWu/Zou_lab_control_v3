// Device Control (v2 DeviceControlView) and the device log, as pages of the
// Device Manager.  The page shows the instrument's fields as the workbench
// reads them (read_device) -- its reading, the desired value, the device's
// own limits -- and tunes one field per Apply (tune_device).  Who may tune
// what (claims, protected fields, accepted risk) is the workbench's answer,
// shown as each row's reason; the page never decides it.  The reading is
// taken again whenever it may have gone stale under the page: its window
// shown or brought forward, a run letting the device go.  An instrument that
// is slow to read is then not asked: its rows stand as this program last read
// or set them, until Refresh reads them all again.  A number is read in
// the unit that shows it between 1 and 1000, in the family its device shows it
// in (defaultUnit), chosen once, at the window's first reading; a unit the
// operator picks stays, and the apparatus keeps it (read_device keep): the
// field opens in it next time, and is recorded and scanned in it.
import { Field, StatusStrip, alignUnitPickers, approximateText, command, defaultUnit, element, readoutText, setChecked, setElided, setState, shifted, statusDot, switchButton, titleRow, heldNote, showHeld, } from "../fluent/index.js";
import { queueStatus } from "../shell.js";
/** How long a live field waits after an edit before it tunes (v2: 75 ms). */
const LIVE_DELAY_MS = 75;
/** Device limits' tooltip: what the column is. */
const LIMITS_TIP = "The instrument's own range for this field; the editable window is the tighter of it and the bench policy";
/** A field as its row draws it: what the state's row says and that row's form, as one. */
const tunable = ({ form, ...said }) => ({ ...form, ...said });
/** A draft the field's bounds admit (a whole number for an integer field). */
const within = (value, spec) => typeof value === "number"
    && (spec.minimum == null || value >= spec.minimum) && (spec.maximum == null || value <= spec.maximum) && (spec.kind !== "integer" || Number.isInteger(value));
export class DeviceControlView {
    id;
    ctx;
    root = element("section", "device-control");
    owner;
    refresh = command("Refresh", () => this.read(true));
    /** The device's own commands (a stage's Home and Stop), one button each, and the names they stand for. */
    actions = element("span", "device-actions");
    actionNames = "";
    risk;
    reason = element("p", "note wrap");
    /** A reason several rows share (a run protecting them), said once above the table; those
     * rows are held, saying it only in their tips. A reason of one row stays under it. */
    shared = heldNote();
    sharedReasons = new Set();
    table = element("div", "control-table");
    rows = new Map();
    strip = new StatusStrip();
    device = null;
    localRequest = -1;
    /** v2's tune worker: one write at a time, with only the latest waiting value per field. */
    active = null;
    queued = new Map();
    /** The strip's last word of its own (v2 show_status): "applied <field>" until the next read. */
    note = null;
    /** The read this page has in flight: one at a time, however often it is asked for. */
    reading = -1;
    /** Whether that one asks the instrument for everything, and whether one that does was asked for meanwhile. */
    whole = false;
    wholeNext = false;
    /** Whether a run held the device at the last state: its letting go is a re-read (a scan puts its knobs back). */
    held = false;
    /** Whether this window has chosen the units its rows are read in (once, at its first reading). */
    defaulted = false;
    /** Rows that first reading moved into the family their device shows them in, and the read that brings them. */
    moved = null;
    constructor(id, ctx) {
        this.id = id;
        this.ctx = ctx;
        this.risk = switchButton(on => ctx.transport.send({ action: "accept_device_risk", device: id, accepted: on }, on ? "Accepting the risk…" : "Withdrawing the risk…"), "Accept risk");
        this.risk.classList.add("row-switch");
        const title = titleRow("Owner: none", [this.actions, this.refresh.root, this.risk]);
        this.owner = title.querySelector(".heading");
        const headings = ["Field", "Current", "Desired", "Device limits", "Live", "Apply", "Status"]
            .map((words, index) => element("span", `column-heading${index === 4 || index === 5 ? " centre" : ""}`, words));
        this.table.append(...headings);
        this.root.append(title, this.reason, this.shared, this.table, this.strip.root);
    }
    /** Read the device's fields: `whole`, however long its instrument takes to say them all again; else only where that is
     * quick. Asked again while a read is in flight, that read answers both, unless only the later one is `whole`: it follows. */
    read(whole = false) {
        if (!this.ctx.transport.pending.has(this.reading)) {
            this.note = null;
            this.ask(whole);
        }
        else if (whole && !this.whole) {
            this.note = null;
            this.wholeNext = true;
        }
    }
    ask(whole) {
        this.whole = whole;
        this.wholeNext = false;
        this.reading = this.ctx.transport.send({ action: "read_device", device: this.id, ...(whole ? {} : { unasked: true }) }, "refreshing device settings");
    }
    /** The reading again unasked, for an open device: Current is then the device's, whatever moved it meanwhile (a scan,
     * another node, the panel of one quick to read).  A Desired not yet applied stays -- a re-read never replaces a draft. */
    reread() { if (this.device?.state === "open")
        this.read(); }
    /** Whether the page holds its first whole state: its reading answered (read, or refused), and every row read
     * in the unit it shows it in (the default units that reading chose are read too, or refused). */
    complete() {
        const pending = this.ctx.transport.pending;
        return !pending.has(this.reading) && [...this.rows.values()].every(row => row.unitRequest === null || !pending.has(row.unitRequest));
    }
    update(device, request, failed = false, result) {
        const away = device.state === "disconnected", back = this.device?.state === "disconnected" && device.state === "open";
        this.device = device;
        const completed = this.active?.request === request ? this.active : null;
        if (completed) {
            this.active = null;
            completed.row.tuning = null;
        }
        // The owners by the names the console calls them; the policy's reason under them.
        const policy = device.form.policy;
        this.owner.textContent = `Owner: ${policy?.owners.length ? policy.owners.join(", ") : "none"}`;
        this.sayReason();
        setChecked(this.risk, Boolean(device.risk_accepted));
        this.risk.disabled = !policy?.risk_enabled;
        this.showActions(device.commands ?? []);
        const fields = (device.fields ?? []).map(tunable);
        const byReason = new Map();
        for (const field of fields)
            if (!field.editable && field.reason)
                byReason.set(field.reason, [...(byReason.get(field.reason) ?? []), field.label || field.name]);
        this.sharedReasons = new Set([...byReason].filter(([, rows]) => rows.length > 1).map(([reason]) => reason));
        // A disconnected device's rows are all held, and the policy line says why.
        showHeld(this.shared, away ? "" : [...byReason].filter(([reason]) => this.sharedReasons.has(reason)).map(([reason, rows]) => `${reason}: ${rows.join(", ")}`).join("\n"));
        const alive = new Set(fields.map(field => field.name));
        for (const [name, row] of this.rows)
            if (!alive.has(name)) {
                this.dropRow(row);
                this.rows.delete(name);
            }
        for (const spec of fields) {
            let row = this.rows.get(spec.name);
            if (!row) {
                row = this.makeRow(spec);
                this.rows.set(spec.name, row);
            }
            // A field read in another spelling: a displayed quantity is converted, a number the
            // operator wrote keeps its digits.  The reading, and a Desired that only mirrors it
            // (no draft, or the one just applied), are the device's re-read; a draft not yet
            // applied is now read in the new unit, checked against its bounds there, and waits
            // for the next edit or Apply -- a unit change never tunes by itself.
            const read = row.unitRequest !== null && row.unitRequest === request;
            if (read)
                row.unitRequest = null;
            if (row.spec.unit !== spec.unit || (read && !failed)) {
                const kept = row.draft !== undefined && row.draft !== row.spec.current && !row.applied;
                this.cancelLive(row);
                this.queued.delete(spec.name);
                row.revision++;
                row.applied = "";
                row.error = "";
                if (!kept)
                    row.draft = undefined;
                row.valid = !kept || within(row.draft, spec);
                row.outside = !row.valid;
                row.field.acceptEdit();
            }
            row.spec = spec;
            if (spec.unit_kept)
                row.picked = true;
            if (!spec.editable || device.state !== "open") {
                this.cancelLive(row);
                this.queued.delete(spec.name);
            }
            else if (!spec.live_write)
                this.cancelLive(row);
            if (completed?.row === row) {
                if (!failed)
                    this.note = [`applied ${spec.name}`, "idle"];
                if (row.revision === completed.revision && (spec.unit ?? "") === completed.unit && row.unitRequest === null) {
                    row.applied = failed ? "" : "Applied";
                    row.error = failed ? this.ctx.transport.lastError : "";
                    if (!failed) {
                        const reply = result;
                        // A device that keeps its own grid (a camera's gain: 5 dB reads back 4.999976 dB) read back what the
                        // operator asked, as the ≈ rule shows it: the box keeps the asked value, so it shows and steps from it.
                        const back = reply?.device === this.id ? reply.readback : undefined;
                        const asked = typeof back === "number" && typeof completed.value === "number"
                            && Number(approximateText(String(back), spec.unit ?? "", spec.step ?? null).replace(/^≈ /, "")) === completed.value;
                        row.draft = back === undefined || asked ? completed.value : back;
                        row.field.acceptEdit();
                    }
                }
            }
            row.field.update(this.desiredSpec(row), request, failed);
            if (row.outside && row.field.input instanceof HTMLInputElement)
                row.field.input.classList.add("invalid");
            // A reading shown rounded ("≈ -23.98 dBm") says every digit in its tooltip; an on/off one has its dot.
            setElided(row.currentWords, spec.current_text, spec.current_exact ?? spec.current_text);
            const flag = typeof spec.current === "boolean";
            if (row.currentDot.hidden === flag)
                row.currentDot.hidden = !flag;
            if (flag)
                setState(row.currentDot, spec.current ? "running" : "idle");
            // The range gives way before the window scrolls (ends in an ellipsis): its tooltip says it whole, every digit.
            setElided(row.limits, spec.limits_text, spec.limits_text ? `${spec.limits_exact ?? spec.limits_text}\n${LIMITS_TIP}` : LIMITS_TIP);
            // Absent, not disabled: a field with no live write leaves its cell empty.
            row.live.hidden = !spec.live_write;
            setChecked(row.live, row.liveOn);
            row.live.disabled = !spec.editable || row.unitRequest !== null;
            // Apply has something to do only while Desired differs from the reading.
            row.apply.disabled = !spec.editable || !row.valid || row.unitRequest !== null || row.tuning !== null || row.draft === undefined || row.draft === spec.current;
            const waiting = this.queued.has(spec.name);
            const [words, word] = row.unitRequest !== null ? ["Reading unit", "task"]
                : row.tuning !== null ? [waiting ? "Applying; latest queued" : "Applying", "task"]
                    : waiting ? ["Queued latest", "task"]
                        : row.outside ? ["Outside its bounds", "error"]
                            : row.error ? [row.error, "error"]
                                : this.pending(row) ? ["Not applied", "warning"]
                                    : row.applied && spec.editable ? [row.applied, "idle"]
                                        : [spec.status, spec.severity];
            setState(row.dot, word);
            setState(row.status, word);
            row.status.textContent = words;
            row.status.title = spec.reason || words;
            for (const cell of [row.live, row.apply])
                cell.title = spec.reason || "";
        }
        // The units the rows are read in, chosen once: at this window's first reading, then the prefix
        // of a row it moved into its device's family when that reading comes.
        if (request !== undefined && !failed && device.state === "open") {
            if (!this.defaulted && request === this.reading) {
                this.defaulted = true;
                this.defaultUnits([...this.rows.values()], true);
            }
            else if (this.moved?.request === request) {
                const names = this.moved.rows;
                this.moved = null;
                this.defaultUnits([...this.rows.values()].filter(row => names.has(row.spec.name)), false);
            }
        }
        // One picker width, so every number box has the same right edge (v2 _align_headings).
        requestAnimationFrame(() => alignUnitPickers(this.table));
        this.status();
        this.drain();
        // A run that held the device let it go: what it moved is back, or wherever it left it.
        const held = Boolean(policy?.owners.length);
        if (this.held && !held)
            this.reread();
        this.held = held;
        // Opened while the device was disconnected, the page read nothing yet.
        if (back && !device.fields)
            this.read();
        if (this.wholeNext && this.complete()) {
            this.wholeNext = false;
            if (device.state === "open")
                this.ask(true);
        }
    }
    /** One button per command the device declares; never disabled while another is in flight, so a Stop reaches a
     * stage whose move is still running.  Its answer is the page's note; the reading is then taken again, since a
     * command moves what the rows show. */
    showActions(names) {
        const key = names.join("\n");
        if (key === this.actionNames)
            return;
        this.actionNames = key;
        this.actions.replaceChildren(...names.map(name => {
            const word = name.replace(/_/g, " ");
            const label = word.charAt(0).toUpperCase() + word.slice(1);
            return command(label, () => {
                this.ctx.transport.request({ action: "device_command", device: this.device?.instance_id, command: name }, `${label}…`).then(answer => {
                    this.read(true);
                    this.note = [typeof answer === "string" && answer ? `${label}: ${answer}` : `${label} done`, "idle"];
                    this.status();
                }, (error) => {
                    this.read(true);
                    this.note = [`${label}: ${error.message}`, "error"];
                    this.status();
                });
            }).root;
        }));
    }
    /** The policy's reason under the owners; a device whose reading was refused, with no fields to show, says why. */
    sayReason() {
        const transport = this.ctx.transport;
        const refused = !this.device?.fields && this.reading !== -1 && !transport.pending.has(this.reading) && transport.lastError;
        this.reason.textContent = refused ? `The device was not read: ${transport.lastError}` : this.device?.form.policy?.reason ?? "Reading the device…";
    }
    status() {
        this.sayReason();
        // v2's words: ready (or that it has nothing to tune) once read, what the last Apply did.
        const fields = this.device?.fields;
        const [text, word] = queueStatus(this.ctx.transport, this.device?.state === "disconnected" ? [`Disconnected: ${this.device.error ?? ""}`, "warning"]
            : (fields && this.note) ?? [!fields ? "refreshing device settings" : fields.length ? "ready" : "No runtime controls", "idle"]);
        this.strip.show(text, word);
    }
    desiredSpec(row) {
        const spec = row.spec;
        const reason = row.unitRequest !== null ? "Reading the new unit" : spec.editable ? "" : spec.reason || "Read only";
        // A reason the page says once (above the table) holds the row; one of its own is said under it.
        return { ...spec, value: row.draft !== undefined ? row.draft : spec.desired, ...(this.sharedReasons.has(reason) ? { held: reason } : { unavailable_reason: reason }),
            note: spec.editable && row.unitRequest === null ? spec.note || "" : "",
            spin: true, inexact: true, pending: this.pending(row) };
    }
    /** Desired written and not yet the device's: differs from its reading, and no Apply has taken it since the edit. */
    pending(row) {
        return row.spec.editable && row.draft !== undefined && row.draft !== row.spec.current && !row.applied;
    }
    makeRow(spec) {
        const row = {};
        row.spec = spec;
        row.draft = undefined;
        row.liveOn = false;
        row.timer = 0;
        row.tuning = null;
        row.revision = 0;
        row.valid = true;
        row.unitRequest = null;
        row.picked = Boolean(spec.unit_kept);
        row.applied = "";
        row.error = "";
        row.outside = false;
        row.field = new Field(`control-${this.id}`, { ...spec, value: spec.desired, spin: true, inexact: true }, {
            // Another spelling is the device's to read (an RF level depends on its
            // load): the row is re-read in it, reading, bounds and limits together
            // (a draft keeps its digits: update). The apparatus keeps the operator's pick.
            unit: unit => {
                this.cancelLive(row);
                this.queued.delete(row.spec.name);
                row.revision++;
                row.picked = true;
                row.unitRequest = this.ctx.transport.send({ action: "read_device", device: this.id, units: { [row.spec.name]: unit }, keep: true, reread: false }, `Reading ${row.spec.label} in ${unit}…`);
                queueMicrotask(() => { if (this.device)
                    this.update(this.device); });
                return row.unitRequest;
            },
            edited: value => { this.edit(row, value); queueMicrotask(() => { if (this.device)
                this.update(this.device); }); },
            cancel: () => {
                this.cancelLive(row);
                this.queued.delete(row.spec.name);
                row.revision++;
                row.draft = undefined;
                row.valid = true;
                row.error = "";
                row.applied = "";
                row.outside = false;
                if (this.device)
                    this.update(this.device);
            },
            commit: value => {
                this.edit(row, value);
                // An explicit value/step completes the local Field, not the device write.
                const local = this.localRequest--;
                queueMicrotask(() => { if (this.device)
                    this.update(this.device, local); });
                return local;
            },
        });
        row.current = element("span", "control-current");
        row.currentDot = statusDot();
        row.currentWords = element("span", "status-text");
        row.current.append(row.currentDot, row.currentWords);
        row.limits = element("span", "note control-limits");
        row.liveCell = element("span", "control-live");
        row.live = switchButton(on => { row.liveOn = on; if (!on)
            this.cancelLive(row); if (this.device)
            this.update(this.device); });
        row.liveCell.append(row.live);
        row.apply = command("Apply", () => this.tune(row, false)).root;
        const statusCell = element("span", "control-status");
        row.dot = statusDot();
        row.status = element("span", "status-text ink");
        statusCell.append(row.dot, row.status);
        // The row's cells in the table's columns: label, Current, the editor's
        // cell, Device limits, Live, Apply, Status; its problem spans the row.
        row.field.root.insertBefore(row.current, row.field.cell);
        row.field.root.insertBefore(row.limits, row.field.problem);
        row.field.root.insertBefore(row.liveCell, row.field.problem);
        row.field.root.insertBefore(row.apply, row.field.problem);
        row.field.root.insertBefore(statusCell, row.field.problem);
        this.table.append(row.field.root);
        return row;
    }
    /** Read `rows` in the units `defaultUnit` picks from their readings, where that is not the one they are read in. A row whose
     * device shows it in another family (its `display_unit`) is first read in that family (`family`), and takes its
     * prefix there when that reading comes. A whole number, and a row the operator read in a unit, stay as they are. */
    defaultUnits(rows, family) {
        const units = {}, moved = new Set();
        for (const row of rows) {
            const spec = row.spec, choices = spec.units ?? [], unit = spec.unit;
            if (row.picked || row.unitRequest !== null || !unit || (spec.kind !== "number" && spec.kind !== "integer"))
                continue;
            const integer = spec.kind === "integer";
            const group = (symbol) => choices.find(choice => choice.value === symbol)?.group;
            const own = spec.display_unit && group(spec.display_unit) ? spec.display_unit : unit;
            if (group(own) !== group(unit)) {
                if (family && !integer) {
                    units[spec.name] = own;
                    moved.add(spec.name);
                }
                continue;
            }
            const at = (value, decade) => typeof value === "number" ? shifted(value, -decade) : null;
            const chosen = defaultUnit(unit, choices.filter(choice => choice.group === group(unit) && typeof choice.decade === "number")
                .map(({ value: symbol, decade }) => ({ symbol, value: at(spec.current, decade), low: at(spec.minimum, decade), high: at(spec.maximum, decade) })), integer);
            if (chosen !== unit)
                units[spec.name] = chosen;
        }
        if (!Object.keys(units).length)
            return;
        const request = this.ctx.transport.send({ action: "read_device", device: this.id, units, reread: false }, "Reading in default units…");
        for (const name of Object.keys(units)) {
            const row = this.rows.get(name);
            this.cancelLive(row);
            this.queued.delete(name);
            row.revision++;
            row.unitRequest = request;
        }
        if (moved.size)
            this.moved = { request, rows: moved };
        queueMicrotask(() => { if (this.device)
            this.update(this.device); });
    }
    edit(row, value) {
        row.outside = false;
        const valid = value !== undefined;
        if (row.valid === valid && (!valid || Object.is(row.draft, value)))
            return;
        row.revision++;
        row.valid = valid;
        row.applied = "";
        row.error = "";
        if (valid)
            row.draft = value;
        this.cancelLive(row);
        if (valid && row.liveOn && row.spec.live_write && row.spec.editable && row.unitRequest === null) {
            row.timer = window.setTimeout(() => { row.timer = 0; this.tune(row, true); }, LIVE_DELAY_MS);
        }
    }
    cancelLive(row) {
        window.clearTimeout(row.timer);
        row.timer = 0;
        if (this.queued.get(row.spec.name)?.live)
            this.queued.delete(row.spec.name);
    }
    tune(row, live) {
        window.clearTimeout(row.timer);
        row.timer = 0;
        if (!row.valid || !row.spec.editable || row.unitRequest !== null || this.device?.state !== "open"
            || (live && (!row.liveOn || !row.spec.live_write)))
            return;
        const value = row.draft !== undefined ? row.draft : row.spec.desired;
        this.queued.set(row.spec.name, { row, value, unit: row.spec.unit ?? "", revision: row.revision, live });
        row.error = "";
        if (this.device)
            this.update(this.device);
    }
    drain() {
        if (this.active)
            return;
        for (const [name, next] of this.queued) {
            this.queued.delete(name);
            const row = this.rows.get(name);
            if (row !== next.row || !row.spec.editable || row.unitRequest !== null || (row.spec.unit ?? "") !== next.unit
                || this.device?.state !== "open" || (next.live && (!row.liveOn || !row.spec.live_write || !row.valid || row.revision !== next.revision)))
                continue;
            const request = this.ctx.transport.send({ action: "tune_device", device: this.id, field: name, value: next.value,
                ...(next.unit ? { unit: next.unit } : {}) }, `applying ${name}`);
            this.active = { ...next, request };
            row.tuning = request;
            if (this.device)
                this.update(this.device);
            return;
        }
    }
    dropRow(row) { this.cancelLive(row); this.queued.delete(row.spec.name); row.field.root.remove(); }
}
/** The device's own console (its stderr ring), read while the page is on
 * screen; a reader scrolled back into it stays where they were. */
export class DeviceLogView {
    id;
    ctx;
    root = element("section", "device-log");
    text = readoutText("No interactions recorded yet.");
    timer = 0;
    shown = "";
    /** The log as last read. */
    log = "";
    /** The read in flight, and whether one has been answered (read, or refused): the log the window shows is there. */
    asking = -1;
    answered = false;
    constructor(id, ctx) {
        this.id = id;
        this.ctx = ctx;
        this.text.classList.add("log-text");
        this.root.append(this.text);
        this.timer = window.setInterval(() => { if (this.root.offsetParent)
            this.poll(); }, 500);
        this.poll();
    }
    /** Whether the log it shows has been read once. */
    read() { return this.answered; }
    poll() { this.asking = this.ctx.transport.send({ action: "get_device_log", device: this.id, lines: 2000 }); }
    /** A state the window was sent: the answer to its newest read is shown; why one was refused, under the log as last read. */
    accept(request, failed, result) {
        if (request === undefined || request !== this.asking)
            return;
        this.answered = true;
        if (!failed)
            this.log = this.linesOf(result);
        const words = failed ? `${this.log}\n${this.ctx.transport.lastError}`.trim() : this.log;
        if (words === this.shown)
            return;
        this.shown = words;
        const follow = this.text.scrollTop >= this.text.scrollHeight - this.text.clientHeight - 4;
        const position = this.text.scrollTop;
        this.text.textContent = words;
        this.text.scrollTop = follow ? this.text.scrollHeight : position;
    }
    linesOf(result) {
        const lines = Array.isArray(result) ? result : Array.isArray(result?.lines) ? result.lines : typeof result === "string" ? result.split("\n") : [];
        return lines.length ? lines.map(String).join("\n") : "No interactions recorded yet.";
    }
    stop() { window.clearInterval(this.timer); }
}
