// Math in a control's words: `$…$` in a label, a header or a cell is a formula, written as the plots write theirs --
// zlc_plot's mathtext, Matplotlib's subset of TeX (crates/zlc-mathtext) -- and set by KaTeX.  Opt-in per program,
// as zlc_plot's read_labels_as_mathtext: a program that never calls readTextAsMath shows every dollar as it is (the
// lab program: its words are device and task names), and the library holds no copy of KaTeX -- the program hands it
// its own.  Where only plain text goes (a tip, a name read aloud, an option), a formula says its words, read from
// KaTeX's MathML: ν − ν_ref, ν₁₂, σ⁺.

/** What the library asks of KaTeX: its renderToString. */
export type MathTypesetter = { renderToString(tex: string, options?: Record<string, unknown>): string };

let typesetter: MathTypesetter | null = null;
const markups = new Map<string, string>();
const spokenWords = new Map<string, string>();
/** A program's formulas are its labels: a few dozen; the oldest go past this. */
const KEPT = 512;
const OPTIONS = { displayMode: false, throwOnError: false, strict: "error", trust: false } as const;

/** From now on `$…$` in control words is math, set by `katex` (the program's own copy). */
export function readTextAsMath(katex: MathTypesetter): void {
  typesetter = katex;
  markups.clear();
  spokenWords.clear();
}

/** A piece of words: plain words, or a formula's TeX. */
export type MathPiece = { math: boolean; text: string };

/** Words split into plain pieces and formulas as Matplotlib reads a text (cbook.is_math_text, mathtext's non_math
 * and math_string): math when the dollars not written `\$` are even and some; `\$` outside a formula is a dollar.
 * Null while math is off, or for words without math. */
export function mathPieces(text: string): MathPiece[] | null {
  if (!typesetter || !text.includes("$")) return null;
  const dollars = text.split("$").length - text.split("\\$").length;
  if (dollars <= 0 || dollars % 2) return null;
  const pieces: MathPiece[] = [];
  let math = false, piece = "";
  for (let at = 0; at < text.length; at++) {
    const char = text[at]!;
    if (char === "\\" && text[at + 1] === "$") { piece += math ? "\\$" : "$"; at++; continue; }
    if (char !== "$") { piece += char; continue; }
    if (piece) pieces.push({ math, text: piece });
    piece = "";
    math = !math;
  }
  if (piece) pieces.push({ math, text: piece });
  return pieces;
}

/** Whether words hold a formula (never while math is off). */
export function hasMath(text: string): boolean {
  return mathPieces(text) !== null;
}

function kept(store: Map<string, string>, key: string, make: () => string): string {
  let made = store.get(key);
  if (made === undefined) {
    made = make();
    if (store.size >= KEPT) store.delete(store.keys().next().value!);
    store.set(key, made);
  }
  return made;
}

const ENTITIES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" };
const escaped = (text: string): string => text.replace(/[&<>"]/g, char => ENTITIES[char]!);

/** A formula as markup: KaTeX's HTML in a `.math` box, named by its words (KaTeX's HTML is hidden from a screen
 * reader). */
export function formulaMarkup(tex: string): string {
  if (!typesetter) return escaped(tex);
  return kept(markups, tex, () =>
    `<span class="math" role="img" aria-label="${escaped(formulaWords(tex))}">${typesetter!.renderToString(tex, { ...OPTIONS, output: "html" })}</span>`);
}

/** Words as markup: each formula KaTeX's, the plain pieces escaped. */
export function mathMarkup(text: string): string {
  const pieces = mathPieces(text);
  return pieces ? pieces.map(piece => piece.math ? formulaMarkup(piece.text) : escaped(piece.text)).join("") : escaped(text);
}

/** Words in plain text: each formula by its words; words without math as they are. */
export function mathPlain(text: string): string {
  const pieces = mathPieces(text);
  return pieces ? pieces.map(piece => piece.math ? formulaWords(piece.text) : piece.text).join("") : text;
}

/** A formula's words: its MathML (KaTeX's) read as plain text -- sub- and superscripts in Unicode where every
 * character has one (ν₁₂, σ⁺), else after `_` or `^` (ν_ref); an accent combined with its letter (p̄); a binary
 * operator spaced (ν − ν_ref). */
export function formulaWords(tex: string): string {
  if (!typesetter) return tex;
  return kept(spokenWords, tex, () => {
    const holder = document.createElement("template");
    holder.innerHTML = typesetter!.renderToString(tex, { ...OPTIONS, output: "mathml" });
    const math = holder.content.querySelector("math");
    return math ? spoken(math).replace(/\s+/g, " ").trim() : holder.content.textContent ?? tex;
  });
}

const LOWERED: Record<string, string> = {
  "0": "₀", "1": "₁", "2": "₂", "3": "₃", "4": "₄", "5": "₅", "6": "₆", "7": "₇", "8": "₈", "9": "₉",
  "+": "₊", "−": "₋", "-": "₋", "=": "₌", "(": "₍", ")": "₎",
  a: "ₐ", e: "ₑ", h: "ₕ", i: "ᵢ", j: "ⱼ", k: "ₖ", l: "ₗ", m: "ₘ", n: "ₙ", o: "ₒ", p: "ₚ", r: "ᵣ", s: "ₛ", t: "ₜ",
  u: "ᵤ", v: "ᵥ", x: "ₓ",
};
const RAISED: Record<string, string> = {
  "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹",
  "+": "⁺", "−": "⁻", "-": "⁻", "=": "⁼", "(": "⁽", ")": "⁾", "∗": "*",
  a: "ᵃ", b: "ᵇ", c: "ᶜ", d: "ᵈ", e: "ᵉ", f: "ᶠ", g: "ᵍ", h: "ʰ", i: "ⁱ", j: "ʲ", k: "ᵏ", l: "ˡ", m: "ᵐ", n: "ⁿ",
  o: "ᵒ", p: "ᵖ", r: "ʳ", s: "ˢ", t: "ᵗ", u: "ᵘ", v: "ᵛ", w: "ʷ", x: "ˣ", y: "ʸ", z: "ᶻ",
};
/** KaTeX's accents (an `mo` over its letter) as combining marks. */
const COMBINING: Record<string, string> = {
  "ˉ": "̄", "¯": "̄", "‾": "̅", "^": "̂", "ˆ": "̂", "~": "̃", "˜": "̃", "˙": "̇",
  "¨": "̈", "⃗": "⃗", "→": "⃗", "ˇ": "̌", "˘": "̆", "ˊ": "́", "´": "́", "ˋ": "̀",
  "`": "̀", "˚": "̊",
};
/** Operators that stand between two terms with a space each side (an `mo` with a term before and after it). */
const SPACED = new Set(["+", "−", "-", "=", "±", "∓", "×", "·", "⋅", "÷", "<", ">", "≤", "≥", "≈", "≠", "≡", "∼", "∝", "→", "←", "↔", "⇒"]);
const graphemes = (text: string): number => [...new Intl.Segmenter().segment(text)].length;

/** A script in Unicode when every character has one, else after its mark (`_` or `^`); primes as they are. */
function script(text: string, glyphs: Record<string, string>, mark: string): string {
  if (/^[′″‴]+$/.test(text)) return text;
  const chars = [...text];
  if (chars.length && chars.every(char => glyphs[char] !== undefined)) return chars.map(char => glyphs[char]).join("");
  return `${mark}${graphemes(text) > 1 && /[\s+−=,]/.test(text) ? `(${text})` : text}`;
}

const grouped = (text: string): string => graphemes(text) > 1 ? `(${text})` : text;

function spoken(node: Element): string {
  const parts = [...node.children];
  const each = (): string => parts.map(spoken).join("");
  const at = (index: number): string => parts[index] ? spoken(parts[index]) : "";
  switch (node.localName) {
    case "annotation": case "annotation-xml": case "mphantom": return "";
    case "mi": case "mn": case "mtext": case "ms": return (node.textContent ?? "").replace(/∣/g, "|").replace(/∥/g, "‖");
    case "mo": {
      const op = node.textContent ?? "";
      if (op === "," || node.getAttribute("separator") === "true") return `${op} `;
      return SPACED.has(op) && node.previousElementSibling && node.nextElementSibling ? ` ${op} ` : op.replace(/∣/g, "|");
    }
    case "mspace": return parseFloat(node.getAttribute("width") ?? "0") > 0 ? " " : "";
    case "msub": return at(0) + script(at(1), LOWERED, "_");
    case "msup": return at(0) + script(at(1), RAISED, "^");
    case "msubsup": return at(0) + script(at(1), LOWERED, "_") + script(at(2), RAISED, "^");
    case "mover": case "munder": {
      const base = at(0), mark = at(1), combining = COMBINING[mark];
      if (combining && graphemes(base) === 1) return base + combining;
      return node.localName === "mover" ? base + script(mark, RAISED, "^") : base + script(mark, LOWERED, "_");
    }
    case "munderover": return at(0) + script(at(1), LOWERED, "_") + script(at(2), RAISED, "^");
    case "mfrac": return `${grouped(at(0))}/${grouped(at(1))}`;
    case "msqrt": return `√${grouped(each())}`;
    case "mroot": return `${script(at(1), RAISED, "^")}√${grouped(at(0))}`;
    default: return each();
  }
}
