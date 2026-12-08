//! Where a font file's bytes come from: the disk, or the memory of a program that carries its
//! fonts in itself (a single-file executable has no `fonts` folder beside it). A file provided
//! here stands at its path as if it were on the disk: every reader of font files asks here.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

fn provided() -> &'static RwLock<HashMap<PathBuf, Arc<Vec<u8>>>> {
    static PROVIDED: OnceLock<RwLock<HashMap<PathBuf, Arc<Vec<u8>>>>> = OnceLock::new();
    PROVIDED.get_or_init(Default::default)
}

/// Hold `data` as the font file at `path`, for the rest of the process.
pub fn provide(path: PathBuf, data: Arc<Vec<u8>>) {
    provided().write().unwrap_or_else(|error| error.into_inner()).insert(path, data);
}

fn held(path: &Path) -> Option<Arc<Vec<u8>>> {
    provided().read().unwrap_or_else(|error| error.into_inner()).get(path).cloned()
}

/// Whether a font file stands at `path`.
pub fn is_file(path: &Path) -> bool { held(path).is_some() || path.is_file() }

/// The bytes of the font file at `path`.
pub fn read(path: &Path) -> std::io::Result<Arc<Vec<u8>>> {
    match held(path) { Some(data) => Ok(data), None => std::fs::read(path).map(Arc::new) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A provided file is found and read at its path with no file there; any other path is the disk's.
    #[test]
    fn a_provided_font_file_stands_at_its_path() {
        let path = PathBuf::from(r"Z:\no such folder\fonts\held.ttf");
        assert!(!is_file(&path) && read(&path).is_err());
        let data = Arc::new(vec![1u8, 2, 3]);
        provide(path.clone(), data.clone());
        assert!(is_file(&path));
        assert!(Arc::ptr_eq(&read(&path).unwrap(), &data));
        assert!(!is_file(&path.with_file_name("other.ttf")));
    }
}
