// Save figure (v2 PanelEditorView's group): where, called what, which format, the file it
// makes; the panel as shown is written as a picture and its archive (the document's `save`),
// asking before either file is written over. The Task Console's Panel Edit page holds it as a
// card; another host of the board (the Atom Workbench) shows the same rows for a panel.
import { checked, command, confirmOverwrite, form, PathEdit, Readout, row as settingRow, Segmented, setChecked, switchButton } from "../fluent/index.js";
/** v2 _IMAGE_FORMATS. */
const FORMATS = ["png", "pdf", "svg"];
/** The moment a file is written, as v2 stamps it (%Y%m%d_%H%M%S). */
function stampNow() {
    const at = new Date(), two = (value) => String(value).padStart(2, "0");
    return `${at.getFullYear()}${two(at.getMonth() + 1)}${two(at.getDate())}_${two(at.getHours())}${two(at.getMinutes())}${two(at.getSeconds())}`;
}
/** v2 stamped_file_name: the operator's name (what a Windows name cannot hold as _) and the moment. */
export function stampedFileName(stem, extension, stamp) {
    const text = [...stem.trim()].map(char => '<>:"/\\|?*'.includes(char) || char.charCodeAt(0) < 32 ? "_" : char).join("") || "untitled";
    return `${text}_${stamp}.${extension}`;
}
const baseName = (path) => path.split(/[\\/]/).pop() ?? path;
export class SaveFigure {
    transport;
    panel;
    /** Directory, Name, Format, File. */
    rows = form();
    command;
    directory;
    autoName;
    name = document.createElement("input");
    format;
    extension = FORMATS[0];
    file = new Readout("");
    directorySet = false;
    nameTyped = false;
    stamp = stampNow();
    panelName = "";
    canSave = false;
    /** `panel`: the panel the document saves. `browse`: whether the host has a folder dialog (Browse…). */
    constructor(transport, panel, browse = true) {
        this.transport = transport;
        this.panel = panel;
        this.directory = new PathEdit(() => this.updateSave(), () => void this.chooseDirectory());
        this.directory.browse.hidden = !browse;
        this.autoName = switchButton(on => { setChecked(this.autoName, on); this.updateSave(); }, "Auto-name");
        setChecked(this.autoName, true);
        this.name.type = "text";
        this.name.placeholder = "File name";
        this.name.spellcheck = false;
        this.name.addEventListener("input", () => { this.nameTyped = true; this.updateSave(); });
        this.format = new Segmented(value => { this.extension = String(value); this.format.setCurrent(this.extension); this.updateSave(); });
        this.format.setChoices(FORMATS.map(extension => [extension, extension.toUpperCase()]));
        this.format.setCurrent(this.extension);
        this.command = command("Save figure", () => this.save(), { role: "primary" });
        this.rows.append(settingRow("Directory", this.directory.root), settingRow("Name", this.autoName, this.name), settingRow("Format", this.format.root), settingRow("File", this.file.root));
        this.updateSave();
    }
    /** What the host knows now: the folder a save starts in (until the operator says otherwise),
     * the panel's name (the file's, until one is typed) and whether there is a picture to save. */
    update(folder, name, canSave) {
        if (!this.directorySet && folder) {
            this.directorySet = true;
            this.directory.value = folder;
        }
        if (!this.nameTyped && this.name.value !== name)
            this.name.value = name;
        this.panelName = name;
        this.canSave = canSave;
        this.updateSave();
    }
    /** v2 _save_path: the directory and the auto (stamped) or typed name, in the picked format; null until both are there. */
    savePath() {
        const directory = this.directory.value.trim().replace(/[\\/]+$/, "");
        if (!directory)
            return null;
        let name;
        if (checked(this.autoName))
            name = stampedFileName(this.panelName, this.extension, this.stamp);
        else {
            // A name's own dots stay ("scan_1.5us"); only a picture format's suffix is replaced by the picked one.
            const typed = this.name.value.trim().replace(/[\\/]/g, "_").replace(/\.(png|pdf|svg)$/i, "");
            if (!typed)
                return null;
            name = `${typed}.${this.extension}`;
        }
        return `${directory.replace(/\//g, "\\")}\\${name}`;
    }
    updateSave() {
        this.name.disabled = checked(this.autoName);
        const path = this.savePath();
        this.file.text = path ?? "";
        this.command.disabled = !(this.canSave && path);
    }
    async chooseDirectory() {
        const chosen = await this.transport.choosePath({ title: "Choose where to save", start: this.directory.value, dir: true });
        if (chosen) {
            this.directory.value = chosen;
            this.updateSave();
        }
    }
    /** v2 _save_figure: the held picture as an image and its archive; the next auto name is stamped anew. */
    save() {
        const path = this.savePath();
        if (!path || this.command.disabled)
            return;
        void this.write(path, this.panelName, false);
        this.stamp = stampNow();
        this.updateSave();
    }
    /** One save of `path`. The host writes over no file unasked: the files already there
     * are listed and the operator chooses Overwrite (the same save, told to) or Cancel. */
    async write(path, name, overwrite) {
        let saved;
        try {
            saved = await this.transport.request({ action: "save", panel: this.panel, path, ...(overwrite ? { overwrite } : {}) }, `saving ${name}`, (_state, sections) => sections.saved);
        }
        catch {
            return;
        }
        const existing = saved?.exists;
        if (Array.isArray(existing)) {
            if (await confirmOverwrite(existing.map(String), this.transport))
                await this.write(path, name, true);
            return;
        }
        const files = Array.isArray(saved) ? saved.map(String) : [];
        if (files.length === 2)
            this.transport.note(`panel saved to ${baseName(files[0])} and ${baseName(files[1])}`);
    }
}
