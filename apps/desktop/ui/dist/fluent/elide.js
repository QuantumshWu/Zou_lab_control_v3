// A line too long for its box ends in an ellipsis, as zlc_ui's labels do
// (QFontMetrics.elidedText); it never runs over its neighbours or is cut
// without one.  The right side is CSS (`.elided` and the other one-line
// classes of fluent.css: text-overflow: ellipsis), so nothing is measured.
// The middle -- only where v2 elides in the middle: a value or a path, a
// node's name, a form label, an info tree name, a panel's producer and axes --
// is measured here with the box's own font, each text once per font, and
// refitted only when its box is resized or its text changes: all the boxes
// a state changed are read together and then written together, so a state
// costs one layout however many it touches.  A formula in the words (math.ts)
// is never cut: it stands whole, measured as the page lays it, and only the
// words around it give up room.
import { setText } from "./dom.js";
import { formulaMarkup, formulaWords, mathPieces } from "./math.js";
const ELLIPSIS = "…";
let pen;
const widths = new Map();
/** The advance of a text in a CSS font, each text measured once per font. */
export function measurer(font) {
    if (pen === undefined)
        pen = document.createElement("canvas").getContext("2d");
    let known = widths.get(font);
    if (!known)
        widths.set(font, known = new Map());
    const cache = known;
    return text => {
        let width = cache.get(text);
        if (width === undefined) {
            if (!pen)
                return 0;
            if (pen.font !== font)
                pen.font = font;
            width = pen.measureText(text).width;
            cache.set(text, width);
        }
        return width;
    };
}
/** A node's font as the canvas takes it (the `font` shorthand is empty when a font-variant has no shorthand spelling). */
export function fontOf(style) {
    return `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
}
/** Words with formulas (math.ts) as a fragment line: each formula whole, the words between given up from their
 * middles; null for words without one (and always while math is off). */
function typeset(text) {
    const pieces = mathPieces(text);
    return pieces && pieces.map(piece => piece.math ? { text: formulaWords(piece.text), html: formulaMarkup(piece.text), elide: null }
        : { text: piece.text, elide: "middle" });
}
/** A formula's width as the page lays it, by its font size and markup (measured in the page: KaTeX sets it in its
 * own fonts, which no canvas font names). */
const formulaWidths = new Map();
const formulaKey = (size, html) => `${size}\u0001${html}`;
let ruler = null;
/** The formulas not measured yet, measured together: written into a hidden box at once, then read (one layout). */
function measureFormulas(wanted) {
    const fresh = new Map();
    for (const formula of wanted) {
        const key = formulaKey(formula.size, formula.html);
        if (!formulaWidths.has(key))
            fresh.set(key, formula);
    }
    if (!fresh.size)
        return;
    if (!ruler) {
        ruler = document.createElement("div");
        ruler.setAttribute("aria-hidden", "true");
        ruler.style.cssText = "position: fixed; left: 0; top: 0; visibility: hidden; white-space: nowrap; pointer-events: none";
        // A formula measured before its fonts came was measured in a fallback: measured again once they come.
        document.fonts?.addEventListener("loadingdone", remeasure);
    }
    if (!ruler.isConnected)
        document.body.append(ruler);
    const boxes = [...fresh.values()].map(({ size, html }) => {
        const box = document.createElement("span");
        box.style.fontSize = size;
        box.innerHTML = html;
        return box;
    });
    ruler.replaceChildren(...boxes);
    [...fresh.keys()].forEach((key, at) => formulaWidths.set(key, boxes[at].getBoundingClientRect().width));
    ruler.replaceChildren();
}
/** Each piece's natural advance: words by `measure`, a formula as the page lays it at font size `size`. */
function advances(fragments, measure, size) {
    return fragments.map(fragment => fragment.html === undefined ? measure(fragment.text) : formulaWidths.get(formulaKey(size, fragment.html)) ?? 0);
}
const formulasOf = (fragments, size) => fragments.flatMap(fragment => fragment.html === undefined ? [] : [{ size, html: fragment.html }]);
/** The advance of words that may hold formulas: the words by `measure` (the canvas, in their font), each formula as
 * the page lays it at font size `size` -- what a column declared from its words is measured with. */
export function typesetWidth(text, measure, size) {
    const fragments = typeset(text);
    if (!fragments)
        return measure(text);
    measureFormulas(formulasOf(fragments, size));
    return advances(fragments, measure, size).reduce((sum, advance) => sum + advance, 0);
}
/** Controls laid out from typesetWidth (a table's columns), laid out again when a formula's fonts come. */
const relayouts = new WeakMap();
const RELAYOUT = "relayoutOnFormulaFonts";
export function relayoutOnFormulaFonts(root, layout) {
    relayouts.set(root, layout);
    root.dataset[RELAYOUT] = "";
}
/** Every formula measured again in the fonts now loaded: the lines holding one fitted again, the controls laid out
 * from them laid out again. */
function remeasure() {
    if (!formulaWidths.size)
        return;
    formulaWidths.clear();
    const lines = new Set();
    for (const formula of document.querySelectorAll(".math"))
        if (formula.parentElement && fitted.has(formula.parentElement))
            lines.add(formula.parentElement);
    fitAll([...lines]);
    for (const root of document.querySelectorAll(`[data-relayout-on-formula-fonts]`))
        relayouts.get(root)?.();
}
const graphemes = (text) => [...new Intl.Segmenter().segment(text)].map(part => part.segment);
/** Qt's ElideMiddle (QTextEngine::elidedText): a text wider than `width` keeps
 * its two ends, a grapheme more of each while both fit beside the ellipsis. */
export function elideMiddle(text, width, measure) {
    if (measure(text) <= width)
        return text;
    const parts = graphemes(text);
    const available = width - measure(ELLIPSIS);
    let [left, right, nextLeft, nextRight, leftWidth, rightWidth] = [0, parts.length, 0, parts.length, 0, 0];
    do {
        [left, right] = [nextLeft, nextRight];
        nextLeft += 1;
        nextRight -= 1;
        leftWidth += measure(parts[nextLeft - 1]);
        rightWidth += measure(parts[nextRight]);
    } while (nextLeft < parts.length && nextRight > 0 && leftWidth + rightWidth < available);
    return `${parts.slice(0, left).join("")}${ELLIPSIS}${parts.slice(right).join("")}`;
}
/** Qt's ElideRight: the head that fits beside the ellipsis. */
export function elideRight(text, width, measure) {
    if (measure(text) <= width)
        return text;
    const parts = graphemes(text);
    const available = width - measure(ELLIPSIS);
    let kept = 0, used = 0;
    while (kept < parts.length && used + measure(parts[kept]) <= available)
        used += measure(parts[kept++]);
    return `${parts.slice(0, kept).join("")}${ELLIPSIS}`;
}
/** What a node says in full: its text before any eliding (a formula by its words). */
export function wholeText(node) {
    const entry = fitted.get(node);
    return entry?.kind === "middle" ? entry.text : entry?.kind === "fragments" ? entry.fragments.map(fragment => fragment.text).join("") : node.textContent ?? "";
}
/** The room a node's whole words take, the words by `measure` (the canvas, in the node's font) and a formula as the
 * page lays it: what a column sized by its labels is measured with. */
export function wholeWidth(node, measure) {
    const entry = fitted.get(node);
    if (entry?.kind !== "fragments" || !entry.fragments.some(fragment => fragment.html !== undefined))
        return measure(wholeText(node));
    const size = getComputedStyle(node).fontSize;
    measureFormulas(formulasOf(entry.fragments, size));
    return advances(entry.fragments, measure, size).reduce((sum, advance) => sum + advance, 0);
}
const fitted = new WeakMap();
/** What a fragment line last drew (its shown texts and classes). */
const drawn = new WeakMap();
const pending = new Set();
const resized = new ResizeObserver(entries => fitAll(entries.map(entry => entry.target)));
function watch(node, entry) {
    if (!fitted.has(node))
        resized.observe(node);
    fitted.set(node, entry);
    // After the change that asked for it, with every other one of that change.
    if (!pending.size)
        queueMicrotask(() => { const nodes = [...pending]; pending.clear(); fitAll(nodes); });
    pending.add(node);
}
/** Read every node's room (one layout), then write every text. */
function fitAll(nodes) {
    const writes = nodes.map(node => {
        const entry = fitted.get(node);
        if (!entry || !node.isConnected)
            return null;
        const style = getComputedStyle(node);
        // The content box: a node's width comes from its layout (a column, flex: 1), never from its text;
        // read to the fraction (clientWidth's whole CSS px would cut a text that fits by a fraction).
        const inset = [style.paddingLeft, style.paddingRight, style.borderLeftWidth, style.borderRightWidth].reduce((sum, side) => sum + (parseFloat(side) || 0), 0);
        const width = node.clientWidth ? node.getBoundingClientRect().width - inset : 0;
        return { node, entry, width, inset, measure: measurer(fontOf(style)), size: style.fontSize };
    });
    // The formulas these lines hold and no line has held before, measured together (one more layout).
    measureFormulas(writes.flatMap(write => write?.entry.kind === "fragments" ? formulasOf(write.entry.fragments, write.size) : []));
    for (const write of writes) {
        if (!write)
            continue;
        const { node, entry, width, inset, measure, size } = write;
        if (entry.kind === "middle") {
            const shown = width > 0 ? elideMiddle(entry.text, width, measure) : entry.text;
            setText(node, shown);
            // A box sized by its words takes the whole text's room (--whole-width, QLabel's sizeHint), never
            // what it shows: sized by an elided text it would cut more on every refit and never grow back.
            const whole = `${Math.ceil(measure(entry.text) * devicePixelRatio) / devicePixelRatio + inset}px`;
            if (node.style.getPropertyValue("--whole-width") !== whole)
                node.style.setProperty("--whole-width", whole);
            if (entry.tip !== "none") {
                const title = entry.tip === "always" || shown !== entry.text ? entry.text : "";
                if (node.title !== title)
                    node.title = title;
            }
        }
        else
            showFragments(node, entry, width, measure, size);
    }
}
/** `node` says `text`, its middle given up while it is wider than the node
 * (v2 ElidedLabel(mode=ElideMiddle), set_display_elide(ElideMiddle)). */
export function setMiddle(node, text, tip = "always") {
    const entry = fitted.get(node);
    if (entry?.kind === "middle" && entry.text === text && entry.tip === tip)
        return;
    // Whole at once (what reads it in this turn reads it all); cut before it is painted.  A fragment line it showed
    // before is gone: shown again, it is drawn again.
    drawn.delete(node);
    setText(node, text);
    watch(node, { kind: "middle", text, tip });
}
/** A control's own words that may hold a formula (math.ts) -- a form's or a row's label: with one, a fragment line,
 * the formula whole and the words around it giving up their middles, the tip in plain words; without, setMiddle.
 * An operator's names (a document's, an object's) are never read so: they are words, whatever they hold. */
export function setTypeset(node, text, tip = "always") {
    const fragments = typeset(text);
    if (fragments)
        setLine(node, fragments, tip, `\u0001${tip}\u0001${text}`);
    else
        setMiddle(node, text, tip);
}
/** v2 elide_fragments: a line of fragments shortened to its node's width with
 * its structure kept -- the fixed pieces whole, the room left shared between
 * the others by equal claim (a piece that fits in its share hands the rest
 * back), none below an ellipsis. */
export function setFragments(node, fragments) {
    setLine(node, fragments, "none", JSON.stringify(fragments));
}
function setLine(node, fragments, tip, signature) {
    const entry = fitted.get(node);
    if (entry?.kind === "fragments" && entry.signature === signature)
        return;
    // Whole at once, as setMiddle writes its text: a box sized by its words (a form's label column) is measured with
    // them all, never with what it held before; cut before it is painted.
    drawFragments(node, fragments, fragments.map(fragment => fragment.text));
    watch(node, { kind: "fragments", fragments: fragments.map(fragment => ({ ...fragment })), signature, tip });
}
function showFragments(node, entry, width, measure, size) {
    const fragments = entry.fragments;
    const natural = advances(fragments, measure, size);
    const shown = fragments.map(fragment => fragment.text);
    const overflows = width > 0 && natural.reduce((sum, value) => sum + value, 0) > width;
    if (overflows) {
        const fixed = fragments.reduce((sum, fragment, at) => sum + (fragment.elide ? 0 : natural[at]), 0);
        let claimants = fragments.flatMap((fragment, at) => fragment.elide && natural[at] ? [at] : []);
        const floor = measure(ELLIPSIS);
        let remaining = Math.max(0, width - fixed);
        while (claimants.length) {
            const share = remaining / claimants.length;
            const satisfied = claimants.filter(at => natural[at] <= share);
            if (!satisfied.length) {
                for (const at of claimants) {
                    const fragment = fragments[at];
                    const allotted = Math.max(Math.floor(share), floor);
                    shown[at] = fragment.elide === "middle" ? elideMiddle(fragment.text, allotted, measure) : elideRight(fragment.text, allotted, measure);
                }
                break;
            }
            for (const at of satisfied)
                remaining -= natural[at];
            claimants = claimants.filter(at => !satisfied.includes(at));
        }
    }
    drawFragments(node, fragments, shown);
    // The tip says the whole words in plain text: always, or while some of them is cut or runs past the node.
    if (entry.tip !== "none") {
        const title = entry.tip === "always" || overflows ? fragments.map(fragment => fragment.text).join("") : "";
        if (node.title !== title)
            node.title = title;
    }
}
/** The fragments as `shown` (their texts, some cut), written only when they differ from what the node shows. */
function drawFragments(node, fragments, shown) {
    const signature = JSON.stringify([shown, fragments.map(fragment => fragment.className ?? ""), fragments.map(fragment => fragment.html ?? "")]);
    if (drawn.get(node) === signature)
        return;
    drawn.set(node, signature);
    node.replaceChildren(...fragments.map((fragment, at) => {
        if (fragment.html !== undefined)
            return document.createRange().createContextualFragment(fragment.html);
        if (!fragment.className)
            return document.createTextNode(shown[at]);
        const span = document.createElement("span");
        span.className = fragment.className;
        span.textContent = shown[at];
        return span;
    }));
}
// A tooltip only while the text is cut (FluentCheckBox; `data-tip-cut`):
// decided when the pointer comes, so nothing is measured until somebody points
// at it.  The words that clip are the node's `.words`, else the node itself; a
// tooltip its owner set is kept.
const tipped = new WeakMap();
document.addEventListener("pointerover", event => {
    const node = event.target?.closest?.("[data-tip-cut]");
    if (!node)
        return;
    if (node.title !== "" && node.title !== (tipped.get(node) ?? ""))
        return;
    const words = node.querySelector(".words") ?? node;
    const tip = words.scrollWidth > words.clientWidth ? words.textContent ?? "" : "";
    tipped.set(node, tip);
    if (node.title !== tip)
        node.title = tip;
}, { passive: true });
