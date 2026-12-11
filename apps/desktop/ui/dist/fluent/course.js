// A course: the steps of a run as it goes (v3 only; the Atom Workbench's solve and scan, not the lab program's), drawn
// by fluent.css `.course-strip`. One line: its nodes -- a dot and its words -- joined by links, done up to the node in
// progress, then the gauge with its words and the words on the step in progress, cut where the line is short (the
// whole in its tooltip). Cards (`cards`): runs side by side, each a card of three lines in its own place while it
// runs, beside the lead -- the gauge, its words, the words, and the course's remark under them. The owner says what
// the course is (CourseView); the strip shows it, updated in place.
import { Keyed, element, keepPlace, reconcileChildren, setText, setTitle } from "./dom.js";
/** One node's view: a dot, its words and the lines under them. */
class NodeView {
    root = element("li", "course-node");
    dot = element("span", "course-dot");
    label = element("span", "course-label");
    detail = element("span", "course-detail");
    note = element("span", "course-note");
    constructor() { this.dot.setAttribute("aria-hidden", "true"); this.root.append(this.dot, this.label, this.detail, this.note); }
    show(node) {
        if (this.root.dataset.state !== node.state)
            this.root.dataset.state = node.state;
        setText(this.label, node.label);
        setText(this.detail, node.detail);
        setText(this.note, node.note ?? "");
        setTitle(this.root, node.title);
        if (node.state === "current")
            this.root.setAttribute("aria-current", "step");
        else
            this.root.removeAttribute("aria-current");
    }
}
/** The course's strip: its nodes joined by links -- a link done up to the node in progress --, the gauge and its
 * words. Updated in place: a node keeps its tooltip while a clock runs. */
export class CourseStrip {
    options;
    root = element("div", "course-strip");
    list = element("ol", "course");
    lead = element("div", "course-lead");
    gauge = element("div", "course-gauge");
    fill = element("span", "course-fill");
    gaugeWords = element("span", "course-gauge-words");
    words = element("span", "course-words");
    remark = element("span", "course-remark");
    nodes = new Keyed(() => new NodeView());
    links = new Keyed(() => { const root = element("li", "course-link"); root.setAttribute("aria-hidden", "true"); return { root }; });
    /** Side by side: each run's place, kept while it runs; a run that ends leaves its place empty for the next one to
     * take, so no other card moves. */
    places = [];
    constructor(options = {}) {
        this.options = options;
        this.root.classList.toggle("cards", !!options.cards);
        this.showRoot(false);
        this.list.setAttribute("aria-label", options.label ?? "Course");
        this.gauge.setAttribute("role", "meter");
        this.gauge.setAttribute("aria-valuemin", "0");
        this.gauge.setAttribute("aria-valuemax", "1");
        this.gauge.append(this.fill);
        this.lead.append(this.gauge, this.gaugeWords, this.words, this.remark);
        this.root.append(this.list, this.lead);
    }
    showRoot(shown) { if (this.options.keepRoom)
        keepPlace(this.root, shown);
    else
        this.root.hidden = !shown; }
    show(view) {
        this.showRoot(!!view);
        if (!view) {
            this.places = [];
            return;
        }
        this.root.classList.toggle("parallel", !!view.parallel);
        const shown = view.parallel ? this.placed(view.nodes) : view.nodes;
        const nodes = this.nodes.sync(shown.map(n => n.key)), links = this.links.sync(view.parallel ? [] : shown.slice(1).map(n => n.key));
        shown.forEach((n, i) => nodes[i].show(n));
        // A link is done when the node it leads to is reached or in progress.
        links.forEach((link, i) => link.root.classList.toggle("done", shown[i + 1].state !== "pending"));
        reconcileChildren(this.list, shown.flatMap((_, i) => i && !view.parallel ? [links[i - 1].root, nodes[i].root] : [nodes[i].root]));
        const gauge = view.gauge;
        this.gauge.hidden = !gauge;
        this.gaugeWords.hidden = !gauge;
        if (gauge) {
            this.fill.style.width = `${100 * gauge.fraction}%`;
            this.gauge.setAttribute("aria-valuenow", String(gauge.fraction));
            this.gauge.setAttribute("aria-valuetext", gauge.words);
            setText(this.gaugeWords, gauge.words);
            setTitle(this.gauge, gauge.title);
            setTitle(this.gaugeWords, gauge.title);
        }
        setText(this.words, view.words);
        setText(this.remark, view.remark ?? "");
        setTitle(this.remark, view.remarkTitle ?? "");
        // The whole course in the root's tooltip: on one line it is cut where the line is short.
        setTitle(this.root, [view.nodes.map(n => [n.label, n.detail, n.note].filter(Boolean).join(" ")).join(view.parallel ? this.options.separator ?? "; " : " → "), gauge?.words ?? "", view.words, view.remark ?? ""].filter(Boolean).join(" · "));
    }
    /** The runs under way in their places (`places`): a new one takes the first empty place, else one after the last;
     * an empty place before a taken one is a vacant node. */
    placed(under) {
        const keys = new Set(under.map(n => n.key)), byKey = new Map(under.map(n => [n.key, n]));
        this.places = this.places.map(key => key !== undefined && keys.has(key) ? key : undefined);
        for (const { key } of under)
            if (!this.places.includes(key)) {
                const free = this.places.indexOf(undefined);
                if (free < 0)
                    this.places.push(key);
                else
                    this.places[free] = key;
            }
        while (this.places.length && this.places.at(-1) === undefined)
            this.places.pop();
        return this.places.map((key, i) => key === undefined ? { key: `vacant ${i}`, label: "", detail: "", note: "", state: "vacant", title: "" } : byKey.get(key));
    }
}
