//! The operator's file dialogs: the Common Item Dialog (IFileOpenDialog / IFileSaveDialog), as
//! v2's QFileDialog shows it, for every program whose pages live in this shell's windows. Each
//! opens where its caller's rule places it (SetFolder: a [`Place`], given the dialog's start and
//! its kind's folder) with v2's caption and filter; Windows' remembered folder of the executable
//! never decides it.
//!
//! A dialog runs on a thread of its own, owned by the asking window (which Windows disables while
//! it is up), so the window's event loop and every other window go on; a window has one dialog
//! open at a time ([`Dialogs`]). Its answer is handed to the caller's `answered`, on the dialog's
//! thread: the caller takes it back to its event loop.
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use windows::Win32::Foundation::HWND;
use windows::Win32::System::Com::{CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED, CoCreateInstance, CoInitializeEx, CoTaskMemFree, CoUninitialize, IServiceProvider};
use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
use windows::Win32::UI::Shell::{
    FILEOPENDIALOGOPTIONS, FOS_FILEMUSTEXIST, FOS_FORCEFILESYSTEM, FOS_NOCHANGEDIR, FOS_OVERWRITEPROMPT, FOS_PATHMUSTEXIST, FOS_PICKFOLDERS,
    FileOpenDialog, FileSaveDialog, IFileDialog, IFileOpenDialog, IFileSaveDialog, IShellItem, SHCreateItemFromParsingName, SIGDN_FILESYSPATH,
    FOS_FORCEPREVIEWPANEON, FOS_ALLOWMULTISELECT, FVM_THUMBNAIL, IFolderView, IFolderView2, IFileDialogEvents, IFileDialogEvents_Impl,
    FDE_OVERWRITE_RESPONSE, FDE_SHAREVIOLATION_RESPONSE, FDEOR_DEFAULT, FDESVR_DEFAULT,
};
use windows::core::{GUID, HSTRING, PCWSTR, Interface, Ref, implement};

/// What a dialog chooses: a file to open or to save, offering a v2 filter; a folder; a saved
/// figure, from large thumbnails with the shell's preview pane, offering a v2 filter.
pub enum Choose { Open(String), Save(String), Folder, Figure(String) }

/// A dialog: what it chooses, its caption, where it opens (`start`: a folder, or a file shown in
/// its folder) and its kind's folder (`home`), where it opens when `start` is gone.
pub struct Spec { pub choose: Choose, pub title: String, pub start: PathBuf, pub home: PathBuf }

impl Spec {
    /// A file to open (`save` false) or to save.
    pub fn file(title: &str, filter: &str, save: bool, start: PathBuf, home: PathBuf) -> Self {
        let choose = if save { Choose::Save(filter.to_owned()) } else { Choose::Open(filter.to_owned()) };
        Spec { choose, title: title.to_owned(), start, home }
    }
}

/// Where a dialog opens and the name it offers, from its start, its kind's folder and whether it
/// saves (the caller's rule: the lab's is `zlc_workbench::workspace::dialog_start`). It reads the
/// disk, so it is asked on the dialog's thread.
pub type Place = fn(&Path, &Path, bool) -> (PathBuf, String);

/// A dialog's answer: the path chosen, None when cancelled, or why it could not be shown.
pub type Answer = Result<Option<String>, String>;

/// The dialogs open now, one per window (`K` names a window) at most.
pub struct Dialogs<K> { open: BTreeSet<K> }

impl<K: Ord> Default for Dialogs<K> { fn default() -> Self { Dialogs { open: BTreeSet::new() } } }

impl<K: Ord + Clone> Dialogs<K> {
    /// `window` opens a dialog; refused while its last one is open.
    pub fn claim(&mut self, window: K) -> Result<(), String> {
        if self.open.insert(window) { Ok(()) } else { Err("This window's file dialog is open: answer it first".into()) }
    }

    /// Whether `window` has a dialog open.
    pub fn is_open(&self, window: &K) -> bool { self.open.contains(window) }

    /// `window`'s dialog answered: it may ask again.
    pub fn release(&mut self, window: &K) { self.open.remove(window); }

    /// Show `spec` for `window`, owned by `parent` (its native window), opening where `place` says,
    /// on a thread of its own; `answered` is given its answer there. Refused while `window`'s last
    /// dialog is open: the caller releases it once the answer is back ([`Dialogs::release`]).
    pub fn show(&mut self, window: K, parent: isize, spec: Spec, place: Place, answered: impl FnOnce(Answer) + Send + 'static) -> Result<(), String> {
        self.claim(window.clone())?;
        std::thread::Builder::new().name("zlc-file-dialog".into()).spawn(move || {
            // SAFETY: this thread's own apartment, single-threaded as the dialog needs, ended once it answered.
            let initialized = unsafe { CoInitializeEx(None, COINIT_APARTMENTTHREADED) }.is_ok();
            let answer = show(parent, &spec, place);
            if initialized { unsafe { CoUninitialize() }; }
            answered(answer);
        }).map(|_| ()).map_err(|error| { self.release(&window); format!("File dialog: {error}") })
    }
}

/// Show `spec`, owned by `parent`, on this thread (a COM single-threaded apartment): the chosen path, None when cancelled.
fn show(parent: isize, spec: &Spec, place: Place) -> Answer {
    let Spec { choose, title, start, home } = spec;
    match choose {
        Choose::Open(filter) => show_dialog(parent, title, Some(false), FOS_FILEMUSTEXIST, filter, start, home, place, false),
        Choose::Save(filter) => show_dialog(parent, title, Some(true), FOS_OVERWRITEPROMPT, filter, start, home, place, false),
        Choose::Folder => show_dialog(parent, title, None, FOS_PICKFOLDERS, "", start, home, place, false),
        // A visual selector for saved figures: archives and their image previews
        // appear together, with large thumbnails and the shell's preview pane.
        Choose::Figure(filter) => show_dialog(parent, title, Some(false), FOS_FILEMUSTEXIST | FOS_FORCEPREVIEWPANEON, filter, start, home, place, true),
    }
}

/// A v2 (Qt) filter, "Apparatus (*.json);;All files (*)", as the dialog's file types: each
/// entry's words and its patterns ("*.json", or "*.*" for Qt's "*"); none offers All files.
pub fn types(filter: &str) -> Vec<(String, String)> {
    let mut types: Vec<(String, String)> = filter.split(";;").map(str::trim).filter(|words| !words.is_empty()).map(|words| {
        let patterns = words.rsplit_once('(').map_or("", |(_, patterns)| patterns.trim_end_matches(')'));
        let patterns: Vec<&str> = patterns.split_whitespace().map(|pattern| if pattern == "*" { "*.*" } else { pattern }).collect();
        (words.to_owned(), patterns.join(";"))
    }).collect();
    if types.is_empty() { types.push(("All files (*)".into(), "*.*".into())); }
    types
}

#[implement(IFileDialogEvents)]
struct FigurePreview;

impl IFileDialogEvents_Impl for FigurePreview_Impl {
    fn OnFolderChange(&self, dialog: Ref<IFileDialog>) -> windows::core::Result<()> {
        // SID_SFolderView is IID_IFolderView. Query after the folder exists,
        // including when navigating into another folder inside the dialog.
        // A shell without this service keeps the preview pane and its normal
        // view controls; it must still allow the user to select an archive.
        if let Some(dialog) = dialog.as_ref() {
            unsafe {
                if let Ok(provider) = dialog.cast::<IServiceProvider>() {
                    if let Ok(view) = provider.QueryService::<IFolderView2>(&IFolderView::IID) {
                        let _ = view.SetViewModeAndIconSize(FVM_THUMBNAIL, 128);
                    }
                }
            }
        }
        Ok(())
    }
    fn OnFileOk(&self, _: Ref<IFileDialog>) -> windows::core::Result<()> { Ok(()) }
    fn OnFolderChanging(&self, _: Ref<IFileDialog>, _: Ref<IShellItem>) -> windows::core::Result<()> { Ok(()) }
    fn OnSelectionChange(&self, _: Ref<IFileDialog>) -> windows::core::Result<()> { Ok(()) }
    fn OnTypeChange(&self, _: Ref<IFileDialog>) -> windows::core::Result<()> { Ok(()) }
    fn OnShareViolation(&self, _: Ref<IFileDialog>, _: Ref<IShellItem>) -> windows::core::Result<FDE_SHAREVIOLATION_RESPONSE> { Ok(FDESVR_DEFAULT) }
    fn OnOverwrite(&self, _: Ref<IFileDialog>, _: Ref<IShellItem>) -> windows::core::Result<FDE_OVERWRITE_RESPONSE> { Ok(FDEOR_DEFAULT) }
}

/// `save`: Some(true) a save, Some(false) an open, None a folder.
#[allow(clippy::too_many_arguments)]
fn show_dialog(parent: isize, title: &str, save: Option<bool>, options: FILEOPENDIALOGOPTIONS, filter: &str, start: &Path, home: &Path, place: Place, previews: bool) -> Answer {
    const CANCELLED: u32 = 0x8007_04C7; // HRESULT_FROM_WIN32(ERROR_CANCELLED)
    let failed = |error: windows::core::Error| format!("File dialog: {error}");
    let (folder, name) = place(start, home, save == Some(true));
    let types = if save.is_some() { types(filter) } else { Vec::new() };
    // A name typed bare takes the first type's extension (Qt suffixFromFilter).
    let extension = types.first().and_then(|(_, patterns)| patterns.split(';').next()).and_then(|pattern| pattern.strip_prefix("*."))
        .filter(|extension| !extension.contains(['*', '?'])).unwrap_or("");
    let words: Vec<(HSTRING, HSTRING)> = types.iter().map(|(words, patterns)| (HSTRING::from(words.as_str()), HSTRING::from(patterns.as_str()))).collect();
    let specs: Vec<COMDLG_FILTERSPEC> = words.iter().map(|(words, patterns)| COMDLG_FILTERSPEC { pszName: PCWSTR(words.as_ptr()), pszSpec: PCWSTR(patterns.as_ptr()) }).collect();
    // SAFETY: COM calls on the dialog's thread, a single-threaded apartment ([`Dialogs::show`]);
    // `specs` points into `words`, alive until Show returns; the returned string is freed once.
    unsafe {
        let dialog: IFileDialog = if save == Some(true) { CoCreateInstance::<_, IFileSaveDialog>(&FileSaveDialog, None, CLSCTX_INPROC_SERVER).map_err(failed)?.into() }
            else { CoCreateInstance::<_, IFileOpenDialog>(&FileOpenDialog, None, CLSCTX_INPROC_SERVER).map_err(failed)?.into() };
        let defaults = dialog.GetOptions().map_err(failed)?;
        let defaults = if previews { defaults & !FOS_ALLOWMULTISELECT } else { defaults };
        dialog.SetOptions(defaults | options | FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR | FOS_PATHMUSTEXIST).map_err(failed)?;
        // Keep the figure picker's remembered view separate from config/pulse
        // dialogs. Selection stays single-file; an NPZ can contain many datasets.
        let events = if previews {
            dialog.SetClientGuid(&GUID::from_u128(0x62fc78cf_546d_48d4_b251_441fc779ac70)).map_err(failed)?;
            let events: IFileDialogEvents = FigurePreview.into();
            let cookie = dialog.Advise(&events).map_err(failed)?;
            Some((events, cookie))
        } else { None };
        if !title.is_empty() { dialog.SetTitle(&HSTRING::from(title)).map_err(failed)?; }
        if !specs.is_empty() { dialog.SetFileTypes(&specs).map_err(failed)?; dialog.SetFileTypeIndex(1).map_err(failed)?; }
        if !extension.is_empty() { dialog.SetDefaultExtension(&HSTRING::from(extension)).map_err(failed)?; }
        let item: IShellItem = SHCreateItemFromParsingName(&HSTRING::from(folder.as_os_str()), None).map_err(failed)?;
        dialog.SetFolder(&item).map_err(failed)?;
        // A folder is never offered as a name: the dialog opens inside it.
        if save.is_some() && !name.is_empty() { dialog.SetFileName(&HSTRING::from(name)).map_err(failed)?; }
        let shown = dialog.Show(Some(HWND(parent as _)));
        if let Some((_, cookie)) = events { let _ = dialog.Unadvise(cookie); }
        if let Err(error) = shown {
            return if error.code().0 as u32 == CANCELLED { Ok(None) } else { Err(failed(error)) };
        }
        let chosen = dialog.GetResult().map_err(failed)?.GetDisplayName(SIGDN_FILESYSPATH).map_err(failed)?;
        let path = chosen.to_string().map_err(|error| error.to_string());
        CoTaskMemFree(Some(chosen.0 as *const _));
        path.map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_filter_offers_its_entries_and_qt_star_as_every_file() {
        assert_eq!(types("Apparatus (*.json);;All files (*)"), [("Apparatus (*.json)".to_owned(), "*.json".to_owned()), ("All files (*)".to_owned(), "*.*".to_owned())]);
        assert_eq!(types("Images (*.png *.jpg)")[0].1, "*.png;*.jpg");
        assert_eq!(types(""), [("All files (*)".to_owned(), "*.*".to_owned())]);
    }

    #[test]
    fn a_window_has_one_dialog_at_a_time_and_others_go_on() {
        let mut dialogs = Dialogs::default();
        dialogs.claim("pulse").unwrap();
        assert!(dialogs.claim("pulse").is_err(), "a second ask of the same window is refused");
        dialogs.claim("console").unwrap();
        dialogs.release(&"pulse");
        dialogs.claim("pulse").unwrap();
    }
}
