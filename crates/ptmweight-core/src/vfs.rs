//! The file system of a run: the disk, or an in-memory tree (spec §9: the wasm module takes input bytes and returns
//! result bytes, with no file system).
//!
//! Every read and write of the inputs and the results goes through here. Without a memory tree installed on the
//! calling thread, these are `std::fs`. Inside [`with_memory`], they read and write the tree only, never the disk,
//! on every target: so the in-memory path is the same code natively (tests) and in wasm32. The tree is thread-local;
//! a run reads its inputs and writes its results on the calling thread (only the starts run on other threads, and
//! they touch no file).
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Cursor};
use std::path::{Component, Path, PathBuf};

/// An in-memory tree: files by path, and the directories made by `create_dir_all` (a file's ancestors are
/// directories too). Paths are kept lexically normalized (no `.`, `..` resolved).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MemFs {
    files: BTreeMap<PathBuf, Vec<u8>>,
    dirs: BTreeSet<PathBuf>,
}

/// `p` without `.` and with `..` applied (lexically).
pub fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

impl MemFs {
    /// An empty tree.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add (or replace) a file.
    pub fn insert(&mut self, path: impl AsRef<Path>, bytes: Vec<u8>) {
        self.files.insert(normalize(path.as_ref()), bytes);
    }

    /// The bytes of the file at `path`, if present.
    pub fn get(&self, path: impl AsRef<Path>) -> Option<&[u8]> {
        self.files.get(&normalize(path.as_ref())).map(Vec::as_slice)
    }

    /// Every file, by path, in path order.
    pub fn files(&self) -> impl Iterator<Item = (&Path, &[u8])> {
        self.files.iter().map(|(p, b)| (p.as_path(), b.as_slice()))
    }

    /// The files under `dir`, by their path relative to it, in path order.
    pub fn files_under(&self, dir: &Path) -> Vec<(PathBuf, &[u8])> {
        let dir = normalize(dir);
        self.files
            .iter()
            .filter_map(|(p, b)| {
                p.strip_prefix(&dir)
                    .ok()
                    .filter(|r| !r.as_os_str().is_empty())
                    .map(|r| (r.to_path_buf(), b.as_slice()))
            })
            .collect()
    }

    fn is_dir(&self, p: &Path) -> bool {
        self.dirs.contains(p)
            || self
                .files
                .keys()
                .any(|f| f != p && f.starts_with(p) && !p.as_os_str().is_empty())
    }

    fn children(&self, p: &Path) -> BTreeSet<PathBuf> {
        let names = self
            .files
            .keys()
            .chain(self.dirs.iter())
            .filter_map(|f| f.strip_prefix(p).ok())
            .filter_map(|r| r.components().next())
            .map(|c| p.join(c));
        names.collect()
    }
}

thread_local! {
    static MEM: RefCell<Option<MemFs>> = const { RefCell::new(None) };
}

/// Run `f` with `fs` as the file system of this thread; returns `f`'s result and the tree as `f` left it. Nested
/// calls replace the outer tree for their duration.
pub fn with_memory<R>(fs: MemFs, f: impl FnOnce() -> R) -> (R, MemFs) {
    struct Restore(Option<MemFs>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let outer = self.0.take();
            MEM.with(|m| *m.borrow_mut() = outer);
        }
    }
    let restore = Restore(MEM.with(|m| m.borrow_mut().replace(fs)));
    let r = f();
    let fs = MEM.with(|m| m.borrow_mut().take()).unwrap_or_default();
    drop(restore);
    (r, fs)
}

/// `Some(f(tree))` inside `with_memory`, else `None`.
fn mem<R>(f: impl FnOnce(&mut MemFs) -> R) -> Option<R> {
    MEM.with(|m| m.borrow_mut().as_mut().map(f))
}

fn not_found(p: &Path) -> io::Error {
    io::Error::new(
        io::ErrorKind::NotFound,
        format!("{}: no such file in the memory file system", p.display()),
    )
}

/// Read a file (the tree, or the disk).
pub fn read(p: impl AsRef<Path>) -> io::Result<Vec<u8>> {
    let p = p.as_ref();
    match mem(|m| m.files.get(&normalize(p)).cloned()) {
        Some(Some(b)) => Ok(b),
        Some(None) => Err(not_found(p)),
        None => std::fs::read(p),
    }
}

/// An error of reading `path` as Python's `str(OSError)` words it (`[Errno 2] No such file or directory: 'p'`), which
/// the tools' messages quote; an error that is not the system's keeps its own text.
pub fn py_os_error(e: &io::Error, path: &Path) -> String {
    let errno = match e.raw_os_error() {
        Some(n) => n,
        None if e.kind() == io::ErrorKind::NotFound => 2,
        None => return e.to_string(),
    };
    let text = io::Error::from_raw_os_error(errno).to_string();
    let reason = text.split(" (os error ").next().unwrap_or(&text);
    let path = crate::inputs::tfopt::py::repr_str(&path.display().to_string());
    format!("[Errno {errno}] {reason}: {path}")
}

/// Read a UTF-8 file (the tree, or the disk).
pub fn read_to_string(p: impl AsRef<Path>) -> io::Result<String> {
    let p = p.as_ref();
    match mem(|m| m.files.get(&normalize(p)).cloned()) {
        Some(Some(b)) => {
            String::from_utf8(b).map_err(|_| io::Error::from(io::ErrorKind::InvalidData))
        }
        Some(None) => Err(not_found(p)),
        None => std::fs::read_to_string(p),
    }
}

/// Write a file (the tree, or the disk).
pub fn write(p: impl AsRef<Path>, bytes: impl AsRef<[u8]>) -> io::Result<()> {
    let p = p.as_ref();
    let bytes = bytes.as_ref();
    match mem(|m| m.insert(p, bytes.to_vec())) {
        Some(()) => Ok(()),
        None => std::fs::write(p, bytes),
    }
}

/// Make a directory and its ancestors (the tree, or the disk).
pub fn create_dir_all(p: impl AsRef<Path>) -> io::Result<()> {
    let p = p.as_ref();
    let done = mem(|m| {
        let mut d = normalize(p);
        while !d.as_os_str().is_empty() {
            m.dirs.insert(d.clone());
            if !d.pop() {
                break;
            }
        }
    });
    match done {
        Some(()) => Ok(()),
        None => std::fs::create_dir_all(p),
    }
}

/// Whether `p` is a file (the tree, or the disk).
pub fn is_file(p: &Path) -> bool {
    mem(|m| m.files.contains_key(&normalize(p))).unwrap_or_else(|| p.is_file())
}

/// Whether `p` is a directory (the tree, or the disk).
pub fn is_dir(p: &Path) -> bool {
    mem(|m| m.is_dir(&normalize(p))).unwrap_or_else(|| p.is_dir())
}

/// Whether `p` exists (the tree, or the disk).
pub fn exists(p: &Path) -> bool {
    mem(|m| {
        let n = normalize(p);
        m.files.contains_key(&n) || m.is_dir(&n)
    })
    .unwrap_or_else(|| p.exists())
}

/// The length of a file in bytes.
pub fn file_len(p: impl AsRef<Path>) -> io::Result<u64> {
    let p = p.as_ref();
    match mem(|m| m.files.get(&normalize(p)).map(|b| b.len() as u64)) {
        Some(Some(n)) => Ok(n),
        Some(None) => Err(not_found(p)),
        None => std::fs::metadata(p).map(|m| m.len()),
    }
}

/// `std::fs::canonicalize`; in memory, the normalized path of an existing entry (there are no links).
pub fn canonicalize(p: impl AsRef<Path>) -> io::Result<PathBuf> {
    let p = p.as_ref();
    match mem(|m| {
        let n = normalize(p);
        (m.files.contains_key(&n) || m.is_dir(&n)).then_some(n)
    }) {
        Some(Some(n)) => Ok(n),
        Some(None) => Err(not_found(p)),
        None => std::fs::canonicalize(p),
    }
}

/// The entries of a directory (`std::fs::read_dir`'s paths; in memory, in path order).
pub fn read_dir(p: impl AsRef<Path>) -> io::Result<Vec<PathBuf>> {
    let p = p.as_ref();
    match mem(|m| {
        let n = normalize(p);
        m.is_dir(&n).then(|| m.children(&n).into_iter().collect())
    }) {
        Some(Some(v)) => Ok(v),
        Some(None) => Err(not_found(p)),
        None => std::fs::read_dir(p)?.map(|e| e.map(|e| e.path())).collect(),
    }
}

/// The current directory (none in memory: relative paths stay relative).
pub fn current_dir() -> io::Result<PathBuf> {
    match mem(|_| ()) {
        Some(()) => Err(io::Error::from(io::ErrorKind::Unsupported)),
        None => std::env::current_dir(),
    }
}

/// A file's bytes as a reader (csv, Parquet, calamine).
pub fn open(p: impl AsRef<Path>) -> io::Result<Cursor<Vec<u8>>> {
    read(p).map(Cursor::new)
}

/// calamine's `open_workbook_auto` on the bytes of `p`: the format from the extension as calamine picks it, else
/// each format in calamine's order.
pub fn open_workbook(
    p: impl AsRef<Path>,
) -> Result<calamine::Sheets<Cursor<Vec<u8>>>, calamine::Error> {
    use calamine::{open_workbook_from_rs, Ods, Sheets, Xls, Xlsb, Xlsx};
    let p = p.as_ref();
    let rs = open(p).map_err(calamine::Error::Io)?;
    Ok(match p.extension().and_then(|e| e.to_str()) {
        Some("xls" | "xla") => {
            Sheets::Xls(open_workbook_from_rs(rs).map_err(calamine::Error::Xls)?)
        }
        Some("xlsx" | "xlsm" | "xlam") => {
            Sheets::Xlsx(open_workbook_from_rs(rs).map_err(calamine::Error::Xlsx)?)
        }
        Some("xlsb") => Sheets::Xlsb(open_workbook_from_rs(rs).map_err(calamine::Error::Xlsb)?),
        Some("ods") => Sheets::Ods(open_workbook_from_rs(rs).map_err(calamine::Error::Ods)?),
        _ => {
            if let Ok(r) = open_workbook_from_rs::<Xls<_>, _>(rs.clone()) {
                Sheets::Xls(r)
            } else if let Ok(r) = open_workbook_from_rs::<Xlsx<_>, _>(rs.clone()) {
                Sheets::Xlsx(r)
            } else if let Ok(r) = open_workbook_from_rs::<Xlsb<_>, _>(rs.clone()) {
                Sheets::Xlsb(r)
            } else if let Ok(r) = open_workbook_from_rs::<Ods<_>, _>(rs) {
                Sheets::Ods(r)
            } else {
                return Err(calamine::Error::Msg("Cannot detect file format"));
            }
        }
    })
}
