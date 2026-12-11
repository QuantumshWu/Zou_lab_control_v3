// A name edited where it stands (v3 only; the Atom Workbench's document and object names, not the lab program's): a
// click (or Enter, F2) on it opens a line edit over its box -- the name's room kept, unseen, so nothing beside it
// moves; the edit at least as wide as the name and room to type, over what stands after it --; Enter or leaving keeps
// the new name, Escape keeps the old one. The owner accepts a name or answers why not. fluent.css `.inline-name`.
import { element } from "./dom.js";
import { setMiddle } from "./elide.js";
const ENGLISH = { tip: name => `${name} (click to rename)`, spoken: (what, name) => `${what}: ${name}, click to rename` };
export class InlineName {
    rename;
    what;
    words;
    root;
    text = element("span", "inline-name-text");
    edit = element("input", "inline-name-edit");
    name = "";
    /** `rename` answers a problem for a refused name, nothing when it is taken; `what` names it for a reader. */
    constructor(rename, what, className = "", words = ENGLISH) {
        this.rename = rename;
        this.what = what;
        this.words = words;
        this.root = element("span", `inline-name ${className}`.trim());
        this.text.tabIndex = 0;
        this.text.setAttribute("role", "button");
        this.edit.type = "text";
        this.edit.spellcheck = false;
        this.edit.hidden = true;
        this.edit.setAttribute("aria-label", what);
        this.root.append(this.text, this.edit);
        this.text.addEventListener("click", () => this.begin());
        this.text.addEventListener("keydown", event => { if (event.key === "Enter" || event.key === "F2") {
            event.preventDefault();
            this.begin();
        } });
        this.edit.addEventListener("keydown", event => {
            if (event.key === "Enter") {
                event.preventDefault();
                this.finish(true);
            }
            if (event.key === "Escape") {
                event.preventDefault();
                event.stopPropagation();
                this.finish(false);
            }
        });
        this.edit.addEventListener("blur", () => this.finish(true));
        this.edit.addEventListener("input", () => { this.edit.removeAttribute("aria-invalid"); this.edit.classList.remove("invalid"); this.edit.title = ""; });
    }
    get editing() { return !this.edit.hidden; }
    keepText(shown) { this.text.style.visibility = shown ? "" : "hidden"; }
    set value(name) {
        this.name = name;
        this.text.title = this.words.tip(name);
        this.text.setAttribute("aria-label", this.words.spoken(this.what, name));
        setMiddle(this.text, name, "cut");
        if (!this.editing)
            this.edit.value = name;
    }
    begin() {
        if (this.editing)
            return;
        // The edit over the name's box: at least as wide as the name, never wider than its slot.
        this.edit.style.width = `${Math.max(this.text.getBoundingClientRect().width, this.root.parentElement ? Math.min(this.root.parentElement.clientWidth * .6, 160) : 160)}px`;
        this.edit.value = this.name;
        this.keepText(false);
        this.edit.hidden = false;
        this.edit.focus();
        this.edit.select();
    }
    finish(keep) {
        if (!this.editing)
            return;
        const name = this.edit.value.trim();
        if (keep && name !== this.name) {
            const problem = this.rename(name);
            if (problem) {
                this.edit.setAttribute("aria-invalid", "true");
                this.edit.classList.add("invalid");
                this.edit.title = problem;
                if (document.activeElement !== this.edit)
                    this.close();
                return;
            }
            this.value = name;
        }
        this.close();
    }
    close() { this.edit.hidden = true; this.keepText(true); this.edit.removeAttribute("aria-invalid"); this.edit.classList.remove("invalid"); this.edit.title = ""; this.edit.value = this.name; }
}
