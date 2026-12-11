// Visual invariants every fluent page keeps, checked headless (a classic script: a test page loads it with
// <script src>, a CDP test evaluates its text; both then call window.visualInvariants).
//
//   check(root?, options?) -> string[]   every failure of rules (i), (ii), (iv)-(x) under `root` (default document)
//   textPlace(node)          -> place    where a text box's or a field's text stands: {capCentre, left, right, align}
//   samePlace(a, b, name)    -> string[] rule (iii): one text shown, then typed into, stands in one place
//
// The rules, in CSS px, at the page's own fonts and tokens:
//  (i)   no two visible texts overlap: each text's box (its em box on its line, cut to what clips it) meets no
//        other's by more than half a px either way -- the texts a canvas draws (canvas.textBoxes(), e.g. LaneView's
//        axis) count too.  Texts in different layers (a popup, a dialog, a menu over the page) are not compared.
//  (ii)  a control's text is centred: the middle of its capitals within half a px of the middle of the control's
//        border box (fluent's rule: the bottom padding --cap-lift puts the capitals, not the line box, on the
//        middle; scale.ts rounds the baseline to a whole Qt px, so half a px is the most it may be off).  Controls:
//        button, select, a text-like input, and the one-line text boxes that claim the rule (.row-label,
//        .field-label, .readout, .heading, .status-text, .section-title, .identity, .table-cell) -- one rule, no
//        control excepted.
//  (iii) a cell's text typed into stands where it stood: its capitals' middle and its aligned edge (right for a
//        number, left for words) within half a px.
//  (iv)  a control in a container that centres it (a table cell, a strip, a list row, a form row) has its border
//        box's middle within half a px of the middle of that container's content box.
//  (v)   texts side by side on one line (the same size, their lines overlapping, at most three em apart) share a
//        baseline within half a px: a label and the value in its field, a name and the words after it.
//  (vi)  nothing stands outside the content box of the box holding it -- a popup, a dialog, a form, a card, a table
//        cell: every visible element inside the nearest of them lies within its padding (half a px), unless a scroll
//        area between them holds it (a table's rows below its fold).
//  (vii) nothing scrolls but the areas that are scroll areas: an element whose content is wider than its box and
//        that shows a scroll bar for it (overflow auto or scroll) fails unless it is a declared sideways scroll area
//        (SCROLL_X), and one taller than its box unless a declared scroll area (SCROLL_Y).  A box that cuts its
//        content (overflow hidden, an ellipsis) is not a scroll bar.
//  (viii) a splitter's handle stands clear of its two panes, and each pane is at least its least size.
//  (ix)  a number box shows no digits past its number's spelling: never more significant digits than the fewest
//        that give the number back at twelve (float dust: 0.30000000000000004 is 0.3) or, for a 32-bit float read
//        back from a device, give that 32-bit float back (0.10000000149011612 is 0.1).  Fewer (a box rounding a long
//        decimal to its width, "≈ 0.1") is fine.  `numberTails(root)` checks this rule alone (a page without
//        fluent's styles).
//  (x)   a table's column stands on its heading's edge: in every row, what the column holds starts where its heading's
//        words start (a heading set right: ends where they end; centred: is centred under them), within half a px --
//        a control by its frame (a box's border, a switch's track, a dot), a formula by its box, words by their letters.  Headings:
//        COLUMN_HEADS; what a row holds in the column is everything drawn within the heading's own box across.
//
// A page opens each of its popups and dialogs and checks again: they are their own layer for (i), and (vi), (vii)
// look inside them as anywhere.
(() => {
  const TOLERANCE = 0.5;
  const CONTROL_TEXT = "button, select, input:not([type=checkbox]):not([type=radio]):not([type=range]):not([type=color]):not([type=file]), "
    + ".row-label, .field-label, .readout, .heading, .status-text, .section-title, .identity, .table-cell";
  const CENTRING = ".table-cell, .strip, .strip-trailing, .list-row, .row, .field-control, .title-row";
  const LAYER = "dialog, [popover], .popup, .popover, .menu, .drop, .tooltip";
  /** The boxes that hold content within their padding (rule (vi)). */
  const HOLDERS = ".popup, dialog, .form, .card, .table-cell";
  /** What hangs into its holder's padding by design (rule (vi)): a name edited where it stands -- its frame, seen only
   * under the pointer or while typed into, reaches out by the field's inset so its words stand on the content edge
   * like the words above and below them (atom-workbench inline-name). */
  const OVERHANG = ".inline-name, .inline-name-text, .inline-name-edit";
  /** The declared scroll areas (rule (vii)): lists, tables, canvases, logs and the panels that are pages of rows. */
  const SCROLL_Y = [".table-view", ".lanes", ".addr-issues", ".menu", ".check-menu", ".drop", ".tree-popup", ".dialog-text", ".flow-graph",
    ".config-column", ".settings-body", ".logic-editor-body", ".log-text", ".dt-viewport", ".gallery-page", ".point-list", ".pulse-scan",
    ".pulse-config", ".pulse-timeline", ".pulse-table-body", ".pulse-preview-surface", ".slm-plot-scroll", ".device-control",
    ".scene-panel", ".scene-list", ".inspector-panel", ".inspector-body", ".tab-page", ".details-card", ".monitor-tree"].join(", ");
  const SCROLL_X = [".table-view", ".lanes", ".flow-graph", ".log-text", ".dt-viewport", ".pulse-timeline", ".pulse-table-body",
    ".pulse-preview-surface", ".slm-plot-scroll", ".point-review-plot"].join(", ");
  /** Column headings (rule (x)) and, for each, the table they head (the nearest of TABLES above it). */
  const COLUMN_HEADS = ".column-heading, .table-row.head > .table-cell, .dt-columns .dt-head, .pulse-config-row.head > *, .pulse-config-binding.head > span, .pulse-target-row.head > span";
  const TABLES = ".control-table, .table-view, .data-table, .pulse-config-table, .pulse-config-bindings, .pulse-target-card";
  /** What a cell draws, measured by its frame: a control or a mark (rule (x)); words are measured by their letters. */
  const FRAMED = "input:not([type=hidden]), select, .switch .track, .dot, .check-combo, .segmented, button:not(.switch):not(.step):not(.step-chip):not(.pulse-badge)";
  const metrics = new Map();
  const context = document.createElement("canvas").getContext("2d");

  /** The font of an element's computed style, as a canvas reads it. */
  const fontOf = style => `${style.fontStyle} ${style.fontWeight} ${style.fontSize} ${style.fontFamily}`;
  /** Blink's line metrics for a font: whole-px ascent and descent, the capitals' height. */
  function fontMetrics(style) {
    const font = fontOf(style);
    if (!metrics.has(font)) {
      context.font = font;
      const H = context.measureText("H");
      metrics.set(font, { ascent: Math.round(H.fontBoundingBoxAscent), descent: Math.round(H.fontBoundingBoxDescent), cap: H.actualBoundingBoxAscent, size: parseFloat(style.fontSize) });
    }
    return metrics.get(font);
  }
  const width = (style, text) => { context.font = fontOf(style); return context.measureText(text).width; };
  /** The page's --control in px (a probe a control high). */
  let control = 0;
  function controlHeight() {
    if (!control) {
      const probe = document.createElement("div");
      probe.style.cssText = "position:absolute;visibility:hidden;height:var(--control)";
      document.body.append(probe);
      control = probe.getBoundingClientRect().height;
      probe.remove();
    }
    return control;
  }

  /** Whether a node is drawn: in the layout, not hidden, not see-through (nor in a closed disclosure's body). */
  function shown(node) {
    if (!node.checkVisibility({ opacityProperty: true, visibilityProperty: true, contentVisibilityAuto: true })) return false;
    for (let at = node; at && at.nodeType === 1; at = at.parentElement) {
      const style = getComputedStyle(at);
      if (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse" || Number(style.opacity) === 0) return false;
      if (at.hidden || at.inert) return false;
    }
    const box = node.getBoundingClientRect();
    return box.width > 0 && box.height > 0;
  }

  /** The rectangle a node is seen through: the viewport cut by every ancestor that clips its overflow. */
  function clipOf(node) {
    let clip = { left: 0, top: 0, right: innerWidth, bottom: innerHeight };
    for (let at = node.parentElement; at; at = at.parentElement) {
      const style = getComputedStyle(at);
      if (style.overflowX !== "visible" || style.overflowY !== "visible" || style.contain.includes("paint")) {
        const box = at.getBoundingClientRect();
        const left = box.left + at.clientLeft, top = box.top + at.clientTop;
        clip = { left: Math.max(clip.left, left), top: Math.max(clip.top, top), right: Math.min(clip.right, left + at.clientWidth), bottom: Math.min(clip.bottom, top + at.clientHeight) };
      }
    }
    return clip;
  }
  const cut = (box, clip) => ({ left: Math.max(box.left, clip.left), top: Math.max(box.top, clip.top), right: Math.min(box.right, clip.right), bottom: Math.min(box.bottom, clip.bottom) });
  const area = box => box.right - box.left > TOLERANCE && box.bottom - box.top > TOLERANCE;

  /** Words for a node in a failure. */
  function describe(node) {
    if (!node) return "?";
    const element = node.nodeType === 1 ? node : node.parentElement;
    const id = element.id ? `#${element.id}` : "", classes = [...element.classList].slice(0, 3).map(name => `.${name}`).join("");
    const text = (node.nodeType === 1 && "value" in node && node.value !== undefined && node.tagName !== "BUTTON" ? node.value : node.textContent ?? "").trim().replace(/\s+/g, " ").slice(0, 32);
    return `${element.tagName.toLowerCase()}${id}${classes} "${text}"`;
  }
  const layerOf = node => (node.nodeType === 1 ? node : node.parentElement).closest(LAYER);

  /** The text of a field (input, select): its value laid out as Blink lays a field's one line -- centred in the
   * content box, set to its text-align. */
  function fieldText(field) {
    const style = getComputedStyle(field), box = field.getBoundingClientRect(), m = fontMetrics(style);
    const text = field.tagName === "SELECT" ? field.selectedOptions[0]?.textContent ?? "" : field.value || field.placeholder || "";
    const px = name => parseFloat(style[name]) || 0;
    const content = { left: box.left + px("borderLeftWidth") + px("paddingLeft"), right: box.right - px("borderRightWidth") - px("paddingRight"),
      top: box.top + px("borderTopWidth") + px("paddingTop"), bottom: box.bottom - px("borderBottomWidth") - px("paddingBottom") };
    const line = m.ascent + m.descent, wide = Math.min(width(style, text), content.right - content.left);
    const top = content.top + (content.bottom - content.top - line) / 2;
    const align = style.textAlign === "right" || style.textAlign === "end" ? "right" : style.textAlign === "center" ? "center" : "left";
    const left = align === "right" ? content.right - wide : align === "center" ? (content.left + content.right - wide) / 2 : content.left;
    return { text, left, right: left + wide, top, bottom: top + line, capCentre: top + m.ascent - m.cap / 2, emTop: top + (line - m.size) / 2, emBottom: top + (line + m.size) / 2, align };
  }

  /** Every visible text under `root`: its node, its box (em box, cut to its clip) and its layer. */
  function texts(root) {
    const out = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT, { acceptNode: node => node.textContent.trim() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      const parent = node.parentElement;
      if (!parent || parent.closest("script, style, title, option, svg, canvas, select, button .words > span:not(.current)") || !shown(parent)) continue;
      const style = getComputedStyle(parent), m = fontMetrics(style), clip = clipOf(node);
      const range = document.createRange();
      range.selectNodeContents(node);
      for (const rect of range.getClientRects()) {
        if (rect.width < TOLERANCE) continue;
        const middle = rect.top + rect.height / 2;
        const box = cut({ left: rect.left, right: rect.right, top: middle - m.size / 2, bottom: middle + m.size / 2 }, clip);
        // A formula's glyphs (KaTeX) stand on the line's baseline by its own layout, in its own fonts: overlaps only.
        const formula = parent.closest(".katex") ?? undefined;
        const baseline = formula ? undefined : rect.top + (rect.height - m.ascent - m.descent) / 2 + m.ascent;
        if (area(box)) out.push({ node, box, layer: layerOf(node), baseline, size: m.size, middle, formula });
      }
    }
    for (const field of root.querySelectorAll?.("input, select") ?? []) {
      if (!field.matches(CONTROL_TEXT) || !shown(field)) continue;
      const place = fieldText(field);
      if (!place.text.trim()) continue;
      const box = cut({ left: place.left, right: place.right, top: place.emTop, bottom: place.emBottom }, cut(field.getBoundingClientRect(), clipOf(field)));
      const m = fontMetrics(getComputedStyle(field));
      if (area(box)) out.push({ node: field, box, layer: layerOf(field), baseline: place.top + m.ascent, size: m.size, middle: (place.top + place.bottom) / 2 });
    }
    for (const canvas of root.querySelectorAll?.("canvas") ?? []) {
      if (typeof canvas.textBoxes !== "function" || !shown(canvas)) continue;
      const frame = canvas.getBoundingClientRect(), clip = cut(frame, clipOf(canvas));
      for (const item of canvas.textBoxes()) {
        const box = cut({ left: frame.left + item.left, right: frame.left + item.right, top: frame.top + item.top, bottom: frame.top + item.bottom }, clip);
        if (area(box)) out.push({ node: canvas, box, layer: layerOf(canvas), words: item.text });
      }
    }
    return out;
  }

  /** Rule (i). */
  function overlaps(root) {
    const failures = [], all = texts(root);
    for (let a = 0; a < all.length; a++) for (let b = a + 1; b < all.length; b++) {
      const p = all[a], q = all[b];
      if (p.layer !== q.layer || (p.node === q.node && p.words === undefined)) continue;
      // One formula is one text: KaTeX sets its glyphs against one another (an accent over its letter, a script
      // under the accent), and each is checked against the texts around it, not against its own formula's.
      if (p.formula && p.formula === q.formula) continue;
      const x = Math.min(p.box.right, q.box.right) - Math.max(p.box.left, q.box.left), y = Math.min(p.box.bottom, q.box.bottom) - Math.max(p.box.top, q.box.top);
      if (x > TOLERANCE && y > TOLERANCE)
        failures.push(`(i) texts overlap by ${x.toFixed(1)} x ${y.toFixed(1)} px: ${p.words !== undefined ? `canvas "${p.words}"` : describe(p.node)} and ${q.words !== undefined ? `canvas "${q.words}"` : describe(q.node)}`);
    }
    return failures;
  }

  /** Rule (v): texts side by side on one line -- the same size, their lines overlapping by most of a line, at most
   * three em apart -- share a baseline (a label and its field, a name and its count, a title and its summary). */
  function baselines(root) {
    const failures = [], all = texts(root).filter(item => item.baseline !== undefined);
    for (let a = 0; a < all.length; a++) for (let b = a + 1; b < all.length; b++) {
      const p = all[a], q = all[b];
      if (p.layer !== q.layer || p.node === q.node || Math.abs(p.size - q.size) > 0.01) continue;
      // One line: the box holding both is no more than a couple of lines high (not a panel they both stand in).
      const range = document.createRange();
      range.setStartBefore(p.node);
      range.setEndAfter(q.node);
      const common = range.commonAncestorContainer;
      if ((common.nodeType === 1 ? common : common.parentElement).getBoundingClientRect().height > 3 * p.size) continue;
      const shared = Math.min(p.box.bottom, q.box.bottom) - Math.max(p.box.top, q.box.top);
      const apart = Math.max(p.box.left, q.box.left) - Math.min(p.box.right, q.box.right);
      if (shared < 0.6 * p.size || apart > 3 * p.size) continue;
      const off = q.baseline - p.baseline;
      if (Math.abs(off) > TOLERANCE) failures.push(`(v) baselines differ by ${Math.abs(off).toFixed(2)} px side by side: ${describe(p.node)} and ${describe(q.node)}`);
    }
    return failures;
  }

  /** Where a text box's or a field's text stands (its first line). */
  function textPlace(node) {
    if (node.matches("input, select")) return fieldText(node);
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT, { acceptNode: text => text.textContent.trim() && text.parentElement && shown(text.parentElement)
      && !text.parentElement.closest(".words > span:not(.current), .katex, svg") ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
    const text = walker.nextNode();
    if (!text) return null;
    const range = document.createRange();
    range.selectNodeContents(text);
    const rect = range.getClientRects()[0];
    if (!rect) return null;
    const style = getComputedStyle(text.parentElement), m = fontMetrics(style), own = getComputedStyle(node);
    const align = ["flex-end", "end", "right"].includes(own.justifyContent) || own.textAlign === "right" || own.textAlign === "end" ? "right" : "left";
    const clip = cut(rect, clipOf(text));
    return { text: text.textContent, left: clip.left, right: clip.right, top: rect.top, bottom: rect.bottom, capCentre: rect.top + (rect.height - m.ascent - m.descent) / 2 + m.ascent - m.cap / 2, align };
  }

  /** Rule (ii). */
  function centred(root) {
    const failures = [];
    for (const control of root.querySelectorAll?.(CONTROL_TEXT) ?? []) {
      if (!shown(control)) continue;
      const box = control.getBoundingClientRect();
      // A box holding a control (a cell with an editor, a row label wrapping a check) answers to rule (iv).
      if (!control.matches("input, select") && control.querySelector("input, select, button, .check-combo")) continue;
      // A combo's face is the select's words: measured in the select's box.  A glyph (−, ×, a chevron) is drawn
      // centred by its own metrics (ink.ts), not by the capitals.
      if (control.matches(".combo-face, .glyph")) continue;
      const face = control.matches("select") ? control.querySelector(":scope > .combo-face") : null;
      const place = face ? textPlace(face) : textPlace(control);
      if (!place || !(place.text ?? "").trim()) continue;
      // Only a text on one line in its box is centred by the rule (a wrapped note is not), and a text box only where it
      // is a control high (a box its line's height, a readout in running text, has no room to centre in).
      if (!control.matches("input, select") && place.bottom - place.top > 1.5 * fontMetrics(getComputedStyle(control)).size + 4) continue;
      if (!control.matches("button, input, select") && box.height < controlHeight() - TOLERANCE) continue;
      const off = place.capCentre - (box.top + box.height / 2);
      if (Math.abs(off) > TOLERANCE) failures.push(`(ii) text ${off > 0 ? "low" : "high"} by ${Math.abs(off).toFixed(2)} px in ${describe(control)} (box ${box.height.toFixed(1)} px)`);
    }
    return failures;
  }

  /** Rule (iv). */
  function seated(root) {
    const failures = [];
    for (const control of root.querySelectorAll?.("input:not([type=checkbox]):not([type=radio]), select, button, .check-combo, .spin, .combo") ?? []) {
      const container = control.parentElement;
      if (!container?.matches(CENTRING) || !shown(control)) continue;
      const style = getComputedStyle(container);
      if (style.display.includes("grid") || (style.display.includes("flex") && style.flexDirection.startsWith("column"))) continue;
      const box = control.getBoundingClientRect(), frame = container.getBoundingClientRect();
      const px = name => parseFloat(style[name]) || 0;
      const top = frame.top + px("borderTopWidth") + px("paddingTop"), bottom = frame.bottom - px("borderBottomWidth") - px("paddingBottom");
      // A control taller than its container's room is cut or spills, never centred.
      const off = (box.top + box.bottom) / 2 - (top + bottom) / 2;
      if (Math.abs(off) > TOLERANCE || box.top < top - TOLERANCE || box.bottom > bottom + TOLERANCE)
        failures.push(`(iv) ${describe(control)} ${Math.abs(off) <= TOLERANCE ? "spills out of" : `${off > 0 ? "low" : "high"} by ${Math.abs(off).toFixed(2)} px in`} ${describe(container)} (${box.height.toFixed(1)} in ${(bottom - top).toFixed(1)} px)`);
    }
    return failures;
  }

  /** Rule (iii): the same text before and while typed into. */
  function samePlace(before, after, name = "a cell") {
    if (!before || !after) return [`(iii) ${name}: no text to compare`];
    const failures = [], edge = before.align === "right" ? "right" : "left";
    const dy = after.capCentre - before.capCentre, dx = after[edge] - before[edge];
    if (Math.abs(dy) > TOLERANCE) failures.push(`(iii) ${name}: typed into, its text moves ${dy > 0 ? "down" : "up"} ${Math.abs(dy).toFixed(2)} px`);
    if (Math.abs(dx) > TOLERANCE) failures.push(`(iii) ${name}: typed into, its ${edge} edge moves ${dx > 0 ? "right" : "left"} ${Math.abs(dx).toFixed(2)} px`);
    return failures;
  }

  /** Rule (vi): each visible element within the content box of the holder it stands in. */
  function contained(root) {
    const failures = [];
    for (const node of root.querySelectorAll?.("*") ?? []) {
      if (node.closest("script, style, svg *, option") || node.matches(OVERHANG) || !shown(node)) continue;
      const holder = node.parentElement?.closest(HOLDERS);
      if (!holder || !(root === document || root.contains(holder))) continue;
      // Rows below a scroll area's fold, and what a scroll area holds, are its to show.
      let scrolled = false;
      for (let at = node.parentElement; at && at !== holder.parentElement; at = at.parentElement) {
        const style = getComputedStyle(at);
        if (at.matches(SCROLL_Y) || at.matches(SCROLL_X) || ["auto", "scroll"].includes(style.overflowX) || ["auto", "scroll"].includes(style.overflowY)) { if (at !== holder || at.matches(`${SCROLL_Y}, ${SCROLL_X}`)) { scrolled = true; break; } }
      }
      if (scrolled) continue;
      const box = node.getBoundingClientRect(), frame = holder.getBoundingClientRect(), style = getComputedStyle(holder);
      const px = name => parseFloat(style[name]) || 0;
      const inner = { left: frame.left + px("borderLeftWidth") + px("paddingLeft"), right: frame.right - px("borderRightWidth") - px("paddingRight"),
        top: frame.top + px("borderTopWidth") + px("paddingTop"), bottom: frame.bottom - px("borderBottomWidth") - px("paddingBottom") };
      const out = [["left", inner.left - box.left], ["right", box.right - inner.right], ["top", inner.top - box.top], ["bottom", box.bottom - inner.bottom]]
        .filter(([, by]) => by > TOLERANCE);
      if (out.length) failures.push(`(vi) ${describe(node)} stands out of ${describe(holder)}'s content box: ${out.map(([side, by]) => `${side} ${by.toFixed(1)} px`).join(", ")}`);
    }
    return failures;
  }

  /** Rule (vii): no scroll bar but a declared scroll area's. */
  function scrolls(root) {
    const failures = [];
    for (const node of [...(root === document ? [document.documentElement] : []), ...(root.querySelectorAll?.("*") ?? [])]) {
      if (!shown(node)) continue;
      const style = getComputedStyle(node);
      const bar = value => value === "auto" || value === "scroll";
      if (bar(style.overflowX) && node.scrollWidth > node.clientWidth + TOLERANCE && !node.matches(SCROLL_X))
        failures.push(`(vii) ${describe(node)} scrolls sideways: ${node.scrollWidth} px of content in ${node.clientWidth}`);
      if (bar(style.overflowY) && node.scrollHeight > node.clientHeight + TOLERANCE && !node.matches(SCROLL_Y))
        failures.push(`(vii) ${describe(node)} scrolls up and down: ${node.scrollHeight} px of content in ${node.clientHeight}`);
    }
    return failures;
  }

  /** Rule (viii): a splitter's handle clear of its panes, each pane its least size or more. */
  function splits(root) {
    const failures = [];
    for (const handle of root.querySelectorAll?.(".split-handle") ?? []) {
      if (!shown(handle)) continue;
      const vertical = handle.parentElement.classList.contains("vertical"), grip = handle.getBoundingClientRect();
      for (const pane of [handle.previousElementSibling, handle.nextElementSibling]) {
        if (!pane || !shown(pane)) continue;
        const box = pane.getBoundingClientRect();
        const overlap = vertical ? Math.min(box.bottom, grip.bottom) - Math.max(box.top, grip.top) : Math.min(box.right, grip.right) - Math.max(box.left, grip.left);
        if (overlap > TOLERANCE) failures.push(`(viii) the splitter's handle overlaps ${describe(pane)} by ${overlap.toFixed(1)} px`);
        const least = parseFloat(getComputedStyle(pane)[vertical ? "minHeight" : "minWidth"]) || 0, size = vertical ? box.height : box.width;
        if (size < least - TOLERANCE) failures.push(`(viii) ${describe(pane)} is ${size.toFixed(1)} px, less than its least ${least.toFixed(1)}`);
      }
    }
    return failures;
  }

  /** What a table draws (rule (x)): each framed control or mark by its frame, each line of words by its letters -- a
   * cell typed into by its typed words (they stand where the shown words stood, rule (iii)), a tree's cell by where
   * its top rows start (the disclosure's place, kept where a row folds nothing; a deeper row is indented by design). */
  function drawn(table) {
    const items = [];
    for (const cell of table.querySelectorAll(".table-cell.tree")) {
      const [indent, fold] = cell.children;
      if (shown(cell) && fold && indent.getBoundingClientRect().width < TOLERANCE) items.push({ node: fold, box: fold.getBoundingClientRect() });
    }
    // A formula (KaTeX) by its own box: its glyphs stand inside the struts and spacing it lays them in.
    for (const formula of table.querySelectorAll(".katex")) if (shown(formula)) items.push({ node: formula, box: formula.getBoundingClientRect() });
    for (const input of table.querySelectorAll(".table-cell.editing > input")) {
      if (!shown(input)) continue;
      const place = fieldText(input), frame = input.getBoundingClientRect();
      items.push({ node: input, box: { left: place.left, right: place.right, top: frame.top, bottom: frame.bottom } });
    }
    for (const node of table.querySelectorAll(FRAMED)) {
      if (node.closest(".spin button, .combo button, .segmented button, .table-cell.tree, .table-cell.editing") || !shown(node)) continue;
      const frame = node.matches("input") && node.parentElement.matches(".spin") ? node.parentElement
        : node.matches("select") && node.parentElement.matches(".combo") ? node.parentElement : node;
      items.push({ node, box: frame.getBoundingClientRect() });
    }
    const walker = document.createTreeWalker(table, NodeFilter.SHOW_TEXT, { acceptNode: text => text.textContent.trim() && text.parentElement
      && !text.parentElement.closest("script, style, option, svg, button, select, .check-combo, .switch, .table-cell.tree, .katex") ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
    for (let text = walker.nextNode(); text; text = walker.nextNode()) {
      if (!shown(text.parentElement)) continue;
      // Where the words are laid, seen or scrolled away: a column's place does not depend on the viewport.
      const range = document.createRange();
      range.selectNodeContents(text);
      for (const rect of range.getClientRects()) if (rect.width >= TOLERANCE) items.push({ node: text, box: rect });
    }
    return items;
  }

  /** Rule (x): each column under its heading's edge. */
  function columns(root) {
    const failures = [], tables = new Map();
    for (const head of root.querySelectorAll?.(COLUMN_HEADS) ?? []) {
      if (!shown(head) || !head.textContent.trim()) continue;
      const table = head.closest(TABLES) ?? head.parentElement;
      if (!tables.has(table)) tables.set(table, drawn(table));
      const band = head.getBoundingClientRect(), own = getComputedStyle(head);
      const align = ["flex-end", "flow-end", "end", "right"].includes(own.justifyContent) || ["right", "end"].includes(own.textAlign) ? "right"
        : own.justifyContent === "center" || own.textAlign === "center" ? "centre" : "left";
      const walker = document.createTreeWalker(head, NodeFilter.SHOW_TEXT, { acceptNode: text => text.textContent.trim() ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT });
      const first = walker.nextNode();
      if (!first) continue;
      // Its words: its first text, and with a script or a formula in them ($\nu - \nu_\mathrm{ref}$ / MHz: texts in
      // KaTeX's boxes, then " / MHz") on to the last text that stands with them -- not one in an element of its own
      // beside them.
      const SET = "sub, sup, .math, .math *";
      const home = text => { let at = text.parentElement; while (at && at !== head && at.matches(SET)) at = at.parentElement; return at; };
      let lastText = first;
      if (head.querySelector("sub, sup, .math"))
        for (let next = walker.nextNode(); next; next = walker.nextNode()) if (home(next) === home(first)) lastText = next;
      const range = document.createRange();
      range.setStart(first, 0);
      range.setEnd(lastText, lastText.length);
      const words = range.getBoundingClientRect();
      const edge = align === "right" ? words.right : align === "centre" ? (words.left + words.right) / 2 : words.left;
      // The heading's own row is no row of the column; what the column holds lies within the heading's box across.
      const headRow = head.closest(".table-row, .pulse-config-row, .pulse-config-binding, .pulse-target-row, .dt-columns") ?? head;
      const items = tables.get(table).filter(({ node, box }) => !headRow.contains(node) && !node.parentElement?.closest(COLUMN_HEADS)
        && box.left >= band.left - 1 && box.right <= band.right + 1 && box.top >= band.bottom - TOLERANCE);
      // One row: what stands on one line (its middles within half a control of each other).
      items.sort((a, b) => (a.box.top + a.box.bottom) - (b.box.top + b.box.bottom));
      const rows = [];
      for (const item of items) {
        const middle = (item.box.top + item.box.bottom) / 2, last = rows.at(-1);
        if (last && middle - last.middle <= controlHeight() / 2) last.items.push(item); else rows.push({ middle, items: [item] });
      }
      for (const { items: row } of rows) {
        const first = row.reduce((a, b) => b.box.left < a.box.left ? b : a), last = row.reduce((a, b) => b.box.right > a.box.right ? b : a);
        const at = align === "right" ? last.box.right : align === "centre" ? (first.box.left + last.box.right) / 2 : first.box.left;
        if (Math.abs(at - edge) > TOLERANCE)
          failures.push(`(x) under ${describe(head)} (${align}) ${describe(align === "right" ? last.node : first.node)} ${align === "centre" ? "is centred" : align === "right" ? "ends" : "starts"} ${Math.abs(at - edge).toFixed(1)} px ${at > edge ? "right" : "left"} of its heading's words`);
      }
    }
    return failures;
  }

  /** Rules (i), (ii), (iv)-(x) under `root`; `ignore` drops failures whose words match it (each a reason given). */
  /** Rule (ix): no number box shows digits past its number's spelling. */
  function numberTails(root = document) {
    const failures = [];
    const significant = text => text.replace(/^[+-]/, "").replace(/e.*$/i, "").replace(".", "").replace(/^0+/, "").length;
    for (const input of root.querySelectorAll?.(".spin > input, input.number") ?? []) {
      if (!input.isConnected || input.hidden) continue;
      const text = input.value.trim();
      if (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(text)) continue;
      const value = Number(text);
      if (!Number.isFinite(value)) continue;
      // The number's spelling: at twelve digits, and a 32-bit float's own where it is one and shorter.
      let spelled = String(Number(value.toPrecision(12)));
      if (Math.fround(value) === value) {
        for (let digits = 1; digits <= 9; digits++) {
          const short = String(Number(value.toPrecision(digits)));
          if (Math.fround(Number(short)) === value) { if (short.length < spelled.length) spelled = short; break; }
        }
      }
      if (significant(text) > significant(spelled)) failures.push(`(ix) ${describe(input)} shows ${text}: its number is ${spelled}`);
    }
    return failures;
  }

  function check(root = document, options = {}) {
    const failures = [...overlaps(root), ...centred(root), ...seated(root), ...baselines(root), ...contained(root), ...scrolls(root), ...splits(root), ...numberTails(root), ...columns(root)];
    return options.ignore ? failures.filter(failure => !options.ignore.some(pattern => pattern.test(failure))) : failures;
  }

  window.visualInvariants = { check, textPlace, samePlace, texts, numberTails, columns };
})();
