//! `zlc_durable`'s publication of files: a same-directory temporary synced and
//! renamed into place, and directories created and flushed level by level, so
//! a published name is crash-durable or the error says it is not.

use std::ffi::OsString;
use std::fs::File;
use std::path::{Component, Path, PathBuf};

use crate::error::{ArchiveError, ErrorKind, Result};

/// `Path.expanduser()`: `~` and, on Windows, `~user` as a sibling profile.
fn expand_user(path: &Path) -> Result<PathBuf> {
    let text = path.to_string_lossy();
    if !text.starts_with('~') { return Ok(path.to_path_buf()); }
    let unknown = || ArchiveError::new(ErrorKind::Runtime, "Could not determine home directory.");
    let end = text.find(if cfg!(windows) { &['/', '\\'][..] } else { &['/'][..] }).unwrap_or(text.len());
    let home = if cfg!(windows) {
        std::env::var_os("USERPROFILE").map(PathBuf::from).or_else(|| {
            let drive = PathBuf::from(std::env::var_os("HOMEDRIVE").unwrap_or_default());
            std::env::var_os("HOMEPATH").map(|path| drive.join(path))
        })
    } else {
        std::env::var_os("HOME").map(PathBuf::from)
    };
    let mut home = home.ok_or_else(unknown)?;
    if end != 1 {
        let user = &text[1..end];
        let current = std::env::var("USERNAME").ok();
        if !cfg!(windows) { return Err(unknown()); }
        if current.as_deref() != Some(user) {
            if current.as_deref() != home.file_name().map(|name| name.to_string_lossy()).as_deref() { return Err(unknown()); }
            home = home.with_file_name(user);
        }
    }
    let mut joined = OsString::from(home);
    joined.push(&text[end..]);
    Ok(PathBuf::from(joined))
}

/// A canonical path without the `\\?\` prefix Windows adds.
fn plain(path: PathBuf) -> PathBuf {
    let text = path.to_string_lossy();
    if let Some(rest) = text.strip_prefix(r"\\?\UNC\") { return PathBuf::from(format!(r"\\{rest}")); }
    if let Some(rest) = text.strip_prefix(r"\\?\") { return PathBuf::from(rest); }
    path
}

/// `Path(path).expanduser().resolve()`: absolute and normalized, with the
/// longest existing prefix resolved to its final on-disk name.
pub fn resolve(path: &Path) -> Result<PathBuf> {
    let expanded = expand_user(path)?;
    let absolute = if expanded.is_absolute() { expanded } else { std::env::current_dir().unwrap_or_default().join(expanded) };
    let mut normal = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => { normal.pop(); }
            other => normal.push(other),
        }
    }
    let mut existing = normal.clone();
    let mut tail: Vec<OsString> = Vec::new();
    loop {
        if let Ok(real) = std::fs::canonicalize(&existing) {
            let mut real = plain(real);
            for part in tail.iter().rev() { real.push(part); }
            return Ok(real);
        }
        match (existing.file_name().map(ToOwned::to_owned), existing.parent().map(Path::to_path_buf)) {
            (Some(name), Some(parent)) => { tail.push(name); existing = parent; }
            _ => return Ok(normal),
        }
    }
}

fn not_a_directory(path: &Path) -> ArchiveError { ArchiveError::new(ErrorKind::NotADirectory, path.display().to_string()) }

/// A failed Win32 call (`os.mkdir`, `os.replace`, `os.unlink`) as Python words it.
fn win32(error: &std::io::Error, paths: &[&str]) -> ArchiveError {
    #[cfg(windows)]
    if let Some(code) = error.raw_os_error() { return ArchiveError::windows(code as u32, paths); }
    ArchiveError::os(error, paths.first().copied())
}

/// `os.replace`: `MoveFileExW(source, target, MOVEFILE_REPLACE_EXISTING)`,
/// which refuses a target another handle holds open.
#[cfg(windows)]
fn replace(source: &Path, target: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" { fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32; }
    // As std names a file to Win32: a long absolute path in its verbatim form.
    let wide = |path: &Path| {
        let text = path.to_string_lossy();
        let name = if text.len() < 248 || text.starts_with(r"\\?\") { text.into_owned() }
            else if let Some(share) = text.strip_prefix(r"\\") { format!(r"\\?\UNC\{share}") } else { format!(r"\\?\{text}") };
        std::ffi::OsStr::new(&name).encode_wide().chain(Some(0)).collect::<Vec<u16>>()
    };
    let (source, target) = (wide(source), wide(target));
    // SAFETY: both names are NUL-terminated UTF-16 buffers alive across the call.
    let moved = unsafe { MoveFileExW(source.as_ptr(), target.as_ptr(), 1) };
    if moved == 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
}

#[cfg(not(windows))]
fn replace(source: &Path, target: &Path) -> std::io::Result<()> { std::fs::rename(source, target) }

/// `tempfile.mkstemp(prefix, suffix, dir)`: eight random characters from
/// tempfile's alphabet, created exclusively; a name taken (or, on Windows,
/// refused as a directory would be) draws another, up to `TMP_MAX` names.
fn mkstemp(directory: &Path, prefix: &str, suffix: &str) -> Result<(PathBuf, File)> {
    use std::hash::{BuildHasher, Hasher};
    const CHARACTERS: &[u8] = b"abcdefghijklmnopqrstuvwxyz0123456789_";
    const TMP_MAX: usize = 10_000;
    let mut state = std::collections::hash_map::RandomState::new().build_hasher().finish() | 1;
    for _ in 0..TMP_MAX {
        let name: String = (0..8).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            CHARACTERS[(state % CHARACTERS.len() as u64) as usize] as char
        }).collect();
        let path = directory.join(format!("{prefix}{name}{suffix}"));
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true).create_new(true);
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 0x3);
        match options.open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) => {
                let error = ArchiveError::io(&error, &path.to_string_lossy());
                let retry = error.kind == ErrorKind::FileExists || (cfg!(windows) && error.kind == ErrorKind::Permission && directory.is_dir());
                if !retry { return Err(error); }
            }
        }
    }
    Err(ArchiveError::new(ErrorKind::FileExists, "[Errno 17] No usable temporary file name found"))
}

#[cfg(test)]
thread_local! {
    /// The directories this thread flushed, in order (what a test counts).
    static FLUSHED: std::cell::RefCell<Vec<PathBuf>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[cfg(windows)]
fn flush_handle(directory: &Path) -> std::io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt;
    #[cfg(test)]
    FLUSHED.with(|flushed| flushed.borrow_mut().push(directory.to_path_buf()));
    // GENERIC_WRITE (FlushFileBuffers needs it), shared read/write/delete,
    // FILE_FLAG_BACKUP_SEMANTICS for a directory handle.
    std::fs::OpenOptions::new().access_mode(0x4000_0000).share_mode(0x7).custom_flags(0x0200_0000).open(directory)?.sync_all()
}

#[cfg(not(windows))]
fn flush_handle(directory: &Path) -> std::io::Result<()> { File::open(directory)?.sync_all() }

/// `flush_directory`: durably flush one existing directory or fail explicitly.
pub fn flush_directory(directory: &Path) -> Result<()> {
    let path = resolve(directory)?;
    if !path.is_dir() { return Err(not_a_directory(&path)); }
    flush_handle(&path).map_err(|_| ArchiveError::new(ErrorKind::DirectoryDurability, format!("directory durability flush failed for {}", path.display())))
}

/// `_flush_published`: the flush acknowledging an already visible artifact.
fn flush_published(directory: &Path, published: &Path) -> Result<()> {
    flush_directory(directory).map_err(|error| match error.kind {
        ErrorKind::DirectoryDurability => ArchiveError::new(ErrorKind::DirectoryDurability, format!(
            "{} is published and visible, but its directory entry could not be made crash-durable: {}", published.display(), error.message)),
        _ => error,
    })
}

/// `durable_mkdir`: confirm a directory and its parent entry, creating it when missing.
pub fn durable_mkdir(directory: &Path) -> Result<PathBuf> {
    let target = resolve(directory)?;
    let parent = target.parent().map_or_else(|| target.clone(), Path::to_path_buf);
    if !parent.exists() {
        return Err(ArchiveError::new(ErrorKind::FileNotFound, format!("parent directory does not exist for durable mkdir: {}", parent.display())));
    }
    if !parent.is_dir() { return Err(not_a_directory(&parent)); }
    if let Err(error) = std::fs::create_dir(&target) {
        if error.kind() != std::io::ErrorKind::AlreadyExists { return Err(win32(&error, &[&target.to_string_lossy()])); }
        if !target.is_dir() { return Err(not_a_directory(&target)); }
    }
    flush_published(&target, &target)?;
    if parent != target { flush_published(&parent, &target)?; }
    Ok(target)
}

/// `durable_makedirs`: create each missing level durably (it and the entry in its parent);
/// levels that already exist are only confirmed to be directories, never flushed again.
pub fn durable_makedirs(directory: &Path) -> Result<PathBuf> {
    let target = resolve(directory)?;
    let mut missing = Vec::new();
    let mut anchor = target.clone();
    while !anchor.exists() {
        missing.push(anchor.clone());
        match anchor.parent() { Some(parent) => anchor = parent.to_path_buf(), None => break }
    }
    if !anchor.is_dir() { return Err(not_a_directory(&anchor)); }
    for level in missing.iter().rev() { durable_mkdir(level)?; }
    Ok(target)
}

/// A same-directory staged artifact. Only unfinished temporary names are
/// removed on drop; a visible publication survives a directory-flush failure.
#[derive(Debug)]
pub struct StagedWrite { temporary: PathBuf, destination: PathBuf, published: Option<PathBuf> }

impl StagedWrite {
    pub fn new(target: &Path) -> Result<Self> { Self::with_temporary(target, None, None) }
    pub fn with_temporary(target: &Path, prefix: Option<&str>, suffix: Option<&str>) -> Result<Self> {
        let destination = resolve(target)?;
        let parent = destination.parent().ok_or_else(|| ArchiveError::value("a file needs a parent directory"))?;
        if !parent.is_dir() { return Err(ArchiveError::new(ErrorKind::FileNotFound, format!("target parent directory does not exist: {}", parent.display()))); }
        let name = destination.file_name().map(|name| name.to_string_lossy()).unwrap_or_default();
        let default_prefix=format!(".{name}.");
        let prefix=prefix.unwrap_or(&default_prefix);let suffix=suffix.unwrap_or(".tmp");
        if [prefix,suffix].iter().any(|value|value.contains(['/','\\',':','\0'])) {return Err(ArchiveError::value("temporary name components may not contain separators"));}
        let (temporary, file) = mkstemp(parent, prefix, suffix)?;
        drop(file);
        Ok(Self { temporary, destination, published: None })
    }
    pub fn temporary(&self) -> &Path { &self.temporary }
    pub fn destination(&self) -> &Path { &self.destination }
    pub fn published(&self) -> Option<&Path> { self.published.as_deref() }
    /// Publish one caller-selected unique candidate without consuming the
    /// staged bytes on collision. Candidate spelling can remain a UI policy.
    pub fn finish_exclusive(&mut self, candidate:&Path)->Result<PathBuf>{
        let path=resolve(candidate)?;
        if path.parent()!=self.destination.parent(){return Err(ArchiveError::value("unique candidates must share the staged directory"));}
        if self.published.is_some(){return Err(ArchiveError::value("the artifact was already published"));}
        self.sync_stage()?;
        self.publish_exclusive(&path)?;
        flush_published(self.destination.parent().unwrap(),&self.destination)?;
        Ok(self.destination.clone())
    }

    fn sync_stage(&self)->Result<()>{
        if !std::fs::symlink_metadata(&self.temporary).map_err(|error|ArchiveError::os(&error,None))?.is_file() {return Err(ArchiveError::value("the staged artifact must remain a regular file"));}
        let file=std::fs::OpenOptions::new().read(true).write(true).open(&self.temporary).map_err(|e|ArchiveError::io(&e,&self.temporary.to_string_lossy()))?;
        file.sync_all().map_err(|e|ArchiveError::os(&e,None))
    }

    fn publish_exclusive(&mut self,path:&Path)->Result<()>{
        match std::fs::hard_link(&self.temporary,path){
            Ok(())=>{self.published=Some(path.to_path_buf());std::fs::remove_file(&self.temporary).map_err(|e|ArchiveError::io(&e,&self.temporary.to_string_lossy()))?;}
            Err(error) if error.kind()==std::io::ErrorKind::AlreadyExists=>return Err(ArchiveError::io(&error,&path.to_string_lossy())),
            Err(_)=>{
                let claim=std::fs::OpenOptions::new().write(true).create_new(true).open(path).map_err(|e|ArchiveError::io(&e,&path.to_string_lossy()))?;drop(claim);
                if let Err(error)=replace(&self.temporary,path){let _=std::fs::remove_file(path);return Err(win32(&error,&[&self.temporary.to_string_lossy(),&path.to_string_lossy()]));}
                self.published=Some(path.to_path_buf());
            }
        }
        self.destination=path.to_path_buf();Ok(())
    }

    pub fn finish(&mut self, unique: bool) -> Result<PathBuf> { self.finish_ack(unique, flush_published) }
    fn finish_ack(&mut self, unique: bool, acknowledge: impl Fn(&Path,&Path)->Result<()>) -> Result<PathBuf> {
        if let Some(path) = &self.published { acknowledge(path.parent().unwrap(), path)?; return Ok(path.clone()); }
        self.sync_stage()?;
        if unique {
            let original=self.destination.clone();
            let parent=original.parent().unwrap();
            let stem=original.file_stem().unwrap_or_default().to_string_lossy();
            let extension=original.extension().map(|part|format!(".{}",part.to_string_lossy())).unwrap_or_default();
            for ordinal in 0..10_000 {
                let path=if ordinal==0{original.clone()}else{parent.join(format!("{stem}_{ordinal}{extension}"))};
                match self.publish_exclusive(&path){Ok(())=>break,Err(error) if error.kind==ErrorKind::FileExists=>continue,Err(error)=>return Err(error)}
            }
            if self.published.is_none(){return Err(ArchiveError::new(ErrorKind::FileExists,"no unoccupied artifact name remains"));}
        } else {
            replace(&self.temporary,&self.destination).map_err(|error|win32(&error,&[&self.temporary.to_string_lossy(),&self.destination.to_string_lossy()]))?;
            self.published=Some(self.destination.clone());
        }
        acknowledge(self.destination.parent().unwrap(),&self.destination)?;
        Ok(self.destination.clone())
    }

}

impl Drop for StagedWrite {
    fn drop(&mut self) { let _=std::fs::remove_file(&self.temporary); }
}

/// `atomic_write_file(target, writer)`: the same staged publication authority
/// used by hosted Python writers and the standalone native helper.
pub fn atomic_write_file(target: &Path, write: impl FnOnce(File) -> Result<File>) -> Result<PathBuf> { staged(target, write)?.finish(false) }

/// [`atomic_write_file`], but a file already there stays as it is, and is the error.
pub fn write_new_file(target: &Path, write: impl FnOnce(File) -> Result<File>) -> Result<PathBuf> {
    let mut staged = staged(target, write)?;
    let destination = staged.destination().to_path_buf();
    staged.finish_exclusive(&destination)
}

/// What `write` writes, beside `target` and not yet there.
fn staged(target: &Path, write: impl FnOnce(File) -> Result<File>) -> Result<StagedWrite> {
    let staged = StagedWrite::new(target)?;
    let file = std::fs::OpenOptions::new().write(true).truncate(true).open(staged.temporary())
        .map_err(|error| ArchiveError::io(&error, &staged.temporary().to_string_lossy()))?;
    drop(write(file)?);
    Ok(staged)
}

/// Claim a new directory (collision is an error), then acknowledge both entries.
pub fn claim_directory(directory:&Path)->Result<PathBuf>{
    let target=resolve(directory)?;
    std::fs::create_dir(&target).map_err(|e|ArchiveError::io(&e,&target.to_string_lossy()))?;
    flush_published(&target,&target)?;
    if let Some(parent)=target.parent(){flush_published(parent,&target)?;}
    Ok(target)
}

#[cfg(test)]
mod staged_tests {
    use super::*;
    fn folder(label:&str)->PathBuf{
        let stamp=std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let path=std::env::temp_dir().join(format!("zlc-stage-{label}-{}-{stamp}",std::process::id()));std::fs::create_dir(&path).unwrap();path
    }
    #[test]fn dropped_writer_keeps_original_and_removes_only_temporary(){
        let root=folder("abort");let target=root.join("data.bin");std::fs::write(&target,b"old").unwrap();
        let staged=StagedWrite::new(&target).unwrap();let temporary=staged.temporary().to_path_buf();std::fs::write(&temporary,b"partial").unwrap();drop(staged);
        assert_eq!(std::fs::read(&target).unwrap(),b"old");assert!(!temporary.exists());std::fs::remove_dir_all(root).unwrap();
    }
    #[test]fn unique_publication_never_replaces_an_existing_name(){
        let root=folder("unique");let target=root.join("data.bin");std::fs::write(&target,b"old").unwrap();
        let mut staged=StagedWrite::new(&target).unwrap();std::fs::write(staged.temporary(),b"new").unwrap();let saved=staged.finish(true).unwrap();
        assert_ne!(saved,target);assert_eq!(std::fs::read(target).unwrap(),b"old");assert_eq!(std::fs::read(saved).unwrap(),b"new");drop(staged);std::fs::remove_dir_all(root).unwrap();
    }
    #[test]
    fn a_new_file_leaves_one_that_is_there_and_nothing_else() {
        let root = folder("new");
        let target = root.join("data.bin");
        let write = |bytes: &'static [u8]| write_new_file(&target, move |mut file| { std::io::Write::write_all(&mut file, bytes).unwrap(); Ok(file) });
        assert_eq!(write(b"first").unwrap(), resolve(&target).unwrap());
        assert_eq!(write(b"second").unwrap_err().kind, ErrorKind::FileExists);
        assert_eq!(std::fs::read(&target).unwrap(), b"first");
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1, "nothing half written stays");
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]fn makedirs_flushes_only_the_levels_it_creates_and_their_parents(){
        let root=resolve(&folder("makedirs")).unwrap();
        let flushed=|work:&dyn Fn()|{FLUSHED.with(|flushed|flushed.borrow_mut().clear());work();FLUSHED.with(|flushed|flushed.borrow().clone())};
        let (day,run)=(root.join("2026_11_12"),root.join("2026_11_12").join("run"));
        assert_eq!(flushed(&||{durable_makedirs(&run).unwrap();}),[day.clone(),root.clone(),run.clone(),day.clone()],"each new level and the entry in its parent");
        assert!(flushed(&||{durable_makedirs(&run).unwrap();}).is_empty(),"a folder that is there is not flushed again");
        assert!(flushed(&||{durable_makedirs(&root).unwrap();}).is_empty());
        std::fs::remove_dir_all(root).unwrap();
    }
    #[test]fn failed_directory_acknowledgement_preserves_visible_publication(){
        let root=folder("ack");let target=root.join("data.bin");let mut staged=StagedWrite::new(&target).unwrap();std::fs::write(staged.temporary(),b"complete").unwrap();
        let error=staged.finish_ack(false,|_,_|Err(ArchiveError::new(ErrorKind::DirectoryDurability,"injected directory flush failure"))).unwrap_err();
        assert_eq!(error.kind,ErrorKind::DirectoryDurability);assert_eq!(staged.published(),Some(target.as_path()));drop(staged);
        assert_eq!(std::fs::read(target).unwrap(),b"complete");std::fs::remove_dir_all(root).unwrap();
    }
}
