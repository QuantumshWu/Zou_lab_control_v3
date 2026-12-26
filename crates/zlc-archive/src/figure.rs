//! `zlc_data.figure_archive`: a figure's arrays and typed datasets as NPZ
//! members beside one strict JSON metadata tree, written and read exactly as
//! the scientific code does (member order, Deflate choice, refusals), and its
//! lineage (the whole causal history, never needed to draw it) as a UTF-8 JSON
//! member of its own. A file from before that member keeps it in the metadata.

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, Write};
use std::path::Path;

use crate::deflate::zlib_compressed_len;
use crate::error::{ArchiveError, ErrorKind, Result};
use crate::json::{dumps, object_path_span, parse_metadata, py_repr_names, py_repr_str, Json, Style};
use crate::manifest::{exact_keys, manifest_array_keys, materialize, members_of, snapshot_from_manifest, snapshot_manifest, ArchiveDataset, ReadDataset};
use crate::npy::{bytes_scalar, read_array, NpyArray, NpySource, MAGIC};
use crate::tree::stripped;
use crate::zip::{ZipReader, ZipWriter};
use zlc_core::acquisition;

pub const FIGURE_SCHEMA: &str = "zlc.figure";
const INFO_KEY: &str = "info";
const LINEAGE_KEY: &str = "lineage";
const LINEAGE_MEMBER: &str = "lineage.json";
const LINEAGE_SCHEMA: &str = "zlc.figure.lineage/1";
const PROBE_BYTES: usize = 1 << 20;
const MIN_SAVINGS: f64 = 0.20;
const WRITE_BUFFER: usize = 16 * 1024 * 1024;
const APPARATUS_TABLE: &str = "apparatus_table";
const APPARATUS_SCHEMA: &str = "zlc.figure.apparatus-table/1";
const APPARATUS_REF: &str = "$apparatus";
/// How deep `_jsonable` recurses, from the sections root (1), before the
/// interpreter's recursion limit stops it (`write_figure_archive` from a script).
const MAX_METADATA_DEPTH: usize = 996;

/// One named figure entry: a plain array or a typed dataset.
pub enum Entry { Array(NpyArray), Dataset(ArchiveDataset) }

/// `_jsonable(sections)`: finite numbers only, and no deeper than Python recurses.
fn check_metadata(value: &Json) -> Result<()> {
    let mut pending: Vec<(&Json, String, usize)> = vec![(value, "metadata".to_owned(), 1)];
    while let Some((value, path, depth)) = pending.pop() {
        if depth > MAX_METADATA_DEPTH { return Err(ArchiveError::new(ErrorKind::Recursion, "maximum recursion depth exceeded")); }
        match value {
            Json::Float(real) if !real.is_finite() => return Err(ArchiveError::type_error(format!("{path} contains a non-finite metadata number"))),
            Json::Array(items) => pending.extend(items.iter().enumerate().rev().map(|(index, item)| (item, format!("{path}[{index}]"), depth + 1))),
            Json::Object(pairs) => pending.extend(pairs.iter().rev().map(|(key, item)| (item, format!("{path}.{key}"), depth + 1))),
            _ => {}
        }
    }
    Ok(())
}

/// Only run/event records and the saved source own apparatus observations.
/// User metadata elsewhere, including similarly named keys, stays literal.
fn apparatus_records(sections: &mut Json, mut visit: impl FnMut(&mut Json) -> Result<()>) -> Result<()> {
    fn run_table(owner: &mut [(String, Json)], visit: &mut impl FnMut(&mut Json) -> Result<()>) -> Result<()> {
        if let Some((_, Json::Object(acquisition))) = owner.iter_mut().find(|(name, _)| name == "acquisition") {
            if let Some((_, Json::Array(runs))) = acquisition.iter_mut().find(|(name, _)| name == "runs") {
                for run in runs {
                    if let Json::Object(fields) = run {
                        if let Some((_, Json::Object(record))) = fields.iter_mut().find(|(name, _)| name == "record") {
                            if let Some((_, apparatus)) = record.iter_mut().find(|(name, _)| name == "apparatus") { visit(apparatus)?; }
                        }
                    }
                }
            }
        }
        Ok(())
    }
    fn record(value: &mut Json, visit: &mut impl FnMut(&mut Json) -> Result<()>) -> Result<()> {
        if let Json::Object(pairs) = value {
            if let Some((_, apparatus)) = pairs.iter_mut().find(|(name, _)| name == "apparatus") { visit(apparatus)?; }
            run_table(pairs, visit)?;
            if let Some((_, Json::Object(window))) = pairs.iter_mut().find(|(name, _)| name == "window") { run_table(window, visit)?; }
        }
        Ok(())
    }
    let Json::Object(sections) = sections else { return Ok(()) };
    for name in ["lineage", "source"] {
        let Some((_, section)) = sections.iter_mut().find(|(key, _)| key == name) else { continue };
        if name == "lineage" {
            if let Json::Object(fields) = section {
                if let Some((_, Json::Array(nodes))) = fields.iter_mut().find(|(name, _)| name == "nodes") {
                    for node in nodes {
                        if let Json::Object(fields) = node {
                            for name in ["record", "event_record"] {
                                if let Some((_, value)) = fields.iter_mut().find(|(key, _)| key == name) { record(value, &mut visit)?; }
                            }
                        }
                    }
                }
            }
        } else if name == "source" {
            if let Json::Object(fields) = section {
                if let Some((_, value)) = fields.iter_mut().find(|(name, _)| name == "run_record") { record(value, &mut visit)?; }
            }
        }
    }
    Ok(())
}

/// Share exactly identical observations, including their context and timestamps.
/// Canonical JSON preserves numeric types that Python-style equality conflates.
fn pack_apparatus(sections: &mut Json) -> Result<Option<Json>> {
    let mut indices = HashMap::new();
    let mut records = Vec::new();
    let mut repeated = false;
    apparatus_records(sections, |value| {
        let key = dumps(value, Style::Figure)?;
        if indices.contains_key(&key) { repeated = true; }
        else { indices.insert(key, records.len()); records.push(value.clone()); }
        Ok(())
    })?;
    if !repeated { return Ok(None); }
    apparatus_records(sections, |value| {
        let index = indices[&dumps(value, Style::Figure)?];
        *value = Json::object([(APPARATUS_REF, Json::Int(index as i128))]);
        Ok(())
    })?;
    Ok(Some(Json::object([("schema", Json::str(APPARATUS_SCHEMA)), ("records", Json::Array(records))])))
}

/// Put back the table's records into `sections`' references. `whole`: `sections` are all the
/// table was written for, so it can have no record they do not use.
fn restore_apparatus(table: &Json, sections: &mut Json, whole: bool) -> Result<()> {
    if table.as_object().is_none() { return Err(ArchiveError::value("figure apparatus table must be an object")); }
    exact_keys(table, &["schema", "records"], "figure apparatus table")?;
    if table.get("schema").and_then(Json::as_str) != Some(APPARATUS_SCHEMA) {
        return Err(ArchiveError::value("unsupported figure apparatus table schema"));
    }
    let records = table.get("records").and_then(Json::as_array).filter(|records| !records.is_empty())
        .ok_or_else(|| ArchiveError::value("figure apparatus table records must be a non-empty array"))?;
    let mut used = HashSet::new();
    apparatus_records(sections, |value| {
        if value.as_object().is_none_or(|fields| fields.len() != 1 || fields[0].0 != APPARATUS_REF) {
            return Err(ArchiveError::value("figure apparatus reference must contain only $apparatus"));
        }
        let index = value.get(APPARATUS_REF).and_then(Json::as_int).and_then(|index| usize::try_from(index).ok())
            .filter(|index| *index < records.len()).ok_or_else(|| ArchiveError::value("figure apparatus reference is out of range"))?;
        used.insert(index);
        *value = records[index].clone();
        Ok(())
    })?;
    if whole && used.len() != records.len() { return Err(ArchiveError::value("figure apparatus table contains unused records")); }
    Ok(())
}

fn unpack_apparatus(info: &mut Json) -> Result<()> {
    let Some(table) = info.remove(APPARATUS_TABLE) else { return Ok(()) };
    let Json::Object(fields) = info else { unreachable!() };
    restore_apparatus(&table, &mut fields.iter_mut().find(|(name, _)| name == "sections").unwrap().1, true)
}

/// Each lineage node's event record.
fn event_records(lineage: &mut Json, mut visit: impl FnMut(&mut Json) -> Result<()>) -> Result<()> {
    let Json::Object(fields) = lineage else { return Ok(()) };
    let Some((_, Json::Array(nodes))) = fields.iter_mut().find(|(name, _)| name == "nodes") else { return Ok(()) };
    for node in nodes {
        let Json::Object(fields) = node else { continue };
        if let Some((_, record)) = fields.iter_mut().find(|(name, _)| name == "event_record") { visit(record)?; }
    }
    Ok(())
}

/// An event history kept in the older list form (a figure opened and saved again, or a plugin's)
/// in columns, when they hold exactly what it says.
fn compact_events(lineage: &mut Json) -> Result<()> {
    event_records(lineage, |record| {
        for (name, encode) in [("acquisition", acquisition::encode_acquisition as fn(&serde_json::Value) -> Option<serde_json::Value>), ("window", acquisition::encode_window)] {
            let Json::Object(fields) = &mut *record else { break };
            let Some((_, stored)) = fields.iter_mut().find(|(key, _)| key == name) else { continue };
            if stored.get("format").is_some() { continue; }
            let plain = stored.to_serde();
            if dumps(&Json::from_serde(&plain), Style::Figure).ok() != dumps(stored, Style::Figure).ok() { continue; }
            if let Some(encoded) = encode(&plain) { *stored = Json::from_serde(&encoded); }
        }
        Ok(())
    })
}

/// The event histories as readers of the metadata take them, however they are stored.
fn expand_events(lineage: &mut Json) -> Result<()> {
    event_records(lineage, |record| {
        let Json::Object(fields) = record else { return Ok(()) };
        for (name, stored) in fields.iter_mut() {
            if stored.get("format").is_none() { continue; }
            let plain = stored.to_serde();
            let expanded = match name.as_str() {
                "acquisition" => acquisition::expand_acquisition(&plain),
                "window" => acquisition::expand_window(&plain),
                _ => continue,
            }.map_err(ArchiveError::value)?;
            *stored = Json::from_serde(&expanded);
        }
        Ok(())
    })
}

/// The lineage member's text: its repeated apparatus shared within it.
fn lineage_document(mut lineage: Json) -> Result<String> {
    compact_events(&mut lineage)?;
    let mut sections = Json::object([(LINEAGE_KEY, lineage)]);
    let apparatus = pack_apparatus(&mut sections)?;
    let mut document = Json::object([("schema", Json::str(LINEAGE_SCHEMA)), (LINEAGE_KEY, sections.remove(LINEAGE_KEY).unwrap())]);
    if let Some(table) = apparatus { document.insert(APPARATUS_TABLE, table); }
    dumps(&document, Style::Figure)
}

/// The lineage as a file stores it, not yet parsed: what drawing a figure leaves alone. Held
/// in memory, so that a figure saved over its own file still has it.
#[derive(Default)]
pub struct SavedLineage(StoredLineage);

#[derive(Default)]
enum StoredLineage {
    /// A figure with no lineage, or (from `read_archive`) one already in its metadata.
    #[default]
    Absent,
    /// The text of the lineage member.
    Member(Vec<u8>),
    /// The lineage's text inside an older file's metadata, and that file's apparatus table.
    Inline { lineage: String, table: Option<Json> },
}

impl SavedLineage {
    pub fn is_present(&self) -> bool { !matches!(self.0, StoredLineage::Absent) }

    /// The lineage, its shared apparatus restored; `None` when the figure has none.
    pub fn read(&self) -> Result<Option<Json>> {
        match &self.0 {
            StoredLineage::Absent => Ok(None),
            StoredLineage::Member(bytes) => {
                let text = std::str::from_utf8(bytes).map_err(|_| ArchiveError::value("figure lineage is not UTF-8"))?;
                let mut document = parse_metadata(text)?;
                if document.as_object().is_none() { return Err(ArchiveError::value("figure lineage document must be an object")); }
                let keys: &[&str] = if document.get(APPARATUS_TABLE).is_some() { &["schema", LINEAGE_KEY, APPARATUS_TABLE] } else { &["schema", LINEAGE_KEY] };
                exact_keys(&document, keys, "figure lineage document")?;
                let schema = document.get("schema").unwrap();
                if schema.as_str() != Some(LINEAGE_SCHEMA) { return Err(ArchiveError::value(format!("unsupported figure lineage format {}", crate::json::py_repr(schema)))); }
                let table = document.remove(APPARATUS_TABLE);
                let mut sections = Json::object([(LINEAGE_KEY, document.remove(LINEAGE_KEY).unwrap())]);
                if let Some(table) = &table { restore_apparatus(table, &mut sections, true)?; }
                Ok(sections.remove(LINEAGE_KEY))
            }
            StoredLineage::Inline { lineage, table } => {
                let mut sections = Json::object([(LINEAGE_KEY, parse_metadata(lineage)?)]);
                if let Some(table) = table { restore_apparatus(table, &mut sections, false)?; }
                Ok(sections.remove(LINEAGE_KEY))
            }
        }
    }
}

/// `_compression_sample(array)` of the member's stored bytes.
fn compression_sample(data: &[u8]) -> Vec<u8> {
    let wanted = data.len().min(PROBE_BYTES);
    if data.len() <= wanted { return data.to_vec(); }
    let chunk = (wanted / 3).max(1);
    let last = data.len() - chunk;
    [0, last / 2, last].iter().flat_map(|start| data[*start..*start + chunk].iter().copied()).collect()
}

/// `_member_compression(array)`: whole-member Deflate when it earns it.
fn deflates(data: &[u8]) -> bool {
    if data.len() <= PROBE_BYTES { return true; }
    let sample = compression_sample(data);
    sample.is_empty() || zlib_compressed_len(&sample) as f64 <= sample.len() as f64 * (1.0 - MIN_SAVINGS)
}

/// One member's `write` calls: the header, then numpy's 16 MiB data chunks.
fn write_member<W: Write + Seek>(zip: &mut ZipWriter<W>, name: &str, array: &NpyArray) -> std::io::Result<()> {
    let header = array.header();
    let data = array.data_bytes();
    let itemsize = array.dtype.itemsize;
    let step = if itemsize == 0 { usize::MAX } else { (WRITE_BUFFER / itemsize).max(1) * itemsize };
    let mut parts: Vec<&[u8]> = vec![&header];
    if itemsize > 0 { parts.extend(data.chunks(step)); }
    zip.write_member(&format!("{name}.npy"), deflates(&data), &parts)
}

/// `write_figure_archive(stream, name, arrays=..., sections=...)`.
pub fn write_figure_archive<W: Write + Seek>(stream: W, name: &str, arrays: &[(String, Entry)], sections: &Json) -> Result<W> {
    if name.is_empty() || stripped(name) { return Err(ArchiveError::value("figure name must be canonical non-empty text")); }
    if arrays.is_empty() { return Err(ArchiveError::value("a figure archive must carry at least one array")); }
    if sections.as_object().is_none() { return Err(ArchiveError::type_error("figure sections must be a metadata dict")); }
    let materialized: Vec<Option<_>> = arrays.iter().map(|(_, entry)| match entry { Entry::Dataset(dataset) => Some(materialize(&dataset.source)), Entry::Array(_) => None }).collect();
    let mut owners: HashMap<String, &str> = HashMap::new();
    for ((key, _), planes) in arrays.iter().zip(&materialized) {
        if key.is_empty() { return Err(ArchiveError::type_error("figure array names must be non-empty text")); }
        if key == INFO_KEY { return Err(ArchiveError::value(format!("{} is reserved for the metadata document", py_repr_str(INFO_KEY)))); }
        let claimed = match planes { Some(planes) => members_of(key, planes), None => vec![key.clone()] };
        for member in claimed {
            let previous = *owners.entry(member.clone()).or_insert(key);
            if previous != key {
                return Err(ArchiveError::value(format!("figure member name collision for {}: claimed by {} and {}", py_repr_str(&member), py_repr_str(previous), py_repr_str(key))));
            }
        }
    }
    let mut stored: Vec<(String, NpyArray)> = Vec::new();
    let mut datasets: Vec<(String, Json)> = Vec::new();
    for ((key, entry), planes) in arrays.iter().zip(materialized) {
        match (entry, planes) {
            (Entry::Dataset(dataset), Some(planes)) => datasets.push((key.clone(), snapshot_manifest(key, &dataset.reference, planes, &mut stored))),
            (Entry::Array(array), _) => stored.push((key.clone(), array.clone())),
            _ => unreachable!(),
        }
    }
    check_metadata(sections)?;
    let mut sections = sections.clone();
    if !datasets.is_empty() {
        if sections.get("dataset").is_some() { return Err(ArchiveError::value("the dataset section is written from the snapshots themselves")); }
        sections.insert("dataset", Json::Object(datasets));
    }
    let members = Json::Object(stored.iter().map(|(key, array)| (key.clone(), Json::object([
        ("dtype", Json::Str(array.dtype.str())),
        ("shape", Json::Array(array.shape.iter().map(|size| Json::Int(*size as i128)).collect())),
    ]))).collect());
    let lineage = sections.remove(LINEAGE_KEY).map(lineage_document).transpose()?;
    let apparatus = pack_apparatus(&mut sections)?;
    let mut info = Json::object([("schema", Json::str(FIGURE_SCHEMA)), ("name", Json::str(name)), ("members", members), ("sections", sections)]);
    if let Some(table) = apparatus { info.insert(APPARATUS_TABLE, table); }
    let info = dumps(&info, Style::Figure)?;
    let io = |error: std::io::Error| ArchiveError::os(&error, None);
    let mut zip = ZipWriter::new(stream).map_err(io)?;
    write_member(&mut zip, INFO_KEY, &NpyArray::unicode(vec![info], Vec::new())).map_err(io)?;
    if let Some(lineage) = &lineage { zip.write_member(LINEAGE_MEMBER, deflates(lineage.as_bytes()), &[lineage.as_bytes()]).map_err(io)?; }
    for (key, array) in &stored { write_member(&mut zip, key, array).map_err(io)?; }
    zip.finish().map_err(io)
}

/// `atomic_write_file(path, lambda stream: write_figure_archive(stream, ...))`:
/// the archive at its resolved path, durably published.
pub fn write_figure_file(path: &Path, name: &str, arrays: &[(String, Entry)], sections: &Json) -> Result<std::path::PathBuf> {
    crate::durable::atomic_write_file(path, archive_into(name, arrays, sections))
}

/// [`write_figure_file`], but a file already there stays as it is, and is the error.
pub fn write_new_figure_file(path: &Path, name: &str, arrays: &[(String, Entry)], sections: &Json) -> Result<std::path::PathBuf> {
    crate::durable::write_new_file(path, archive_into(name, arrays, sections))
}

fn archive_into<'a>(name: &'a str, arrays: &'a [(String, Entry)], sections: &'a Json) -> impl FnOnce(std::fs::File) -> Result<std::fs::File> + 'a {
    move |file| write_figure_archive(std::io::BufWriter::with_capacity(1 << 20, file), name, arrays, sections)?
        .into_inner().map_err(|error| ArchiveError::os(error.error(), None))
}

// ------------------------------------------------------------- reading

/// An archive's members by name, in metadata order.
pub struct Members { entries: Vec<(String, NpyArray)>, index: HashMap<String, usize> }

impl Members {
    pub fn new(entries: Vec<(String, NpyArray)>) -> Self {
        let index = entries.iter().enumerate().map(|(position, (name, _))| (name.clone(), position)).collect();
        Self { entries, index }
    }
    pub fn get(&self, name: &str) -> Option<&NpyArray> { self.index.get(name).map(|position| &self.entries[*position].1) }
    pub fn iter(&self) -> std::slice::Iter<'_, (String, NpyArray)> { self.entries.iter() }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
}

/// What `read_archive` returns: the metadata, every member, and the typed datasets; what
/// `open_archive` returns: the same with the lineage not in the metadata but apart.
pub struct FigureArchive { pub info: Json, pub arrays: Members, pub datasets: Vec<(String, ReadDataset)>, pub lineage: SavedLineage }

impl FigureArchive {
    pub fn array(&self, name: &str) -> Option<&NpyArray> { self.arrays.get(name) }
    pub fn dataset(&self, name: &str) -> Option<&ReadDataset> { self.datasets.iter().find(|(key, _)| key == name).map(|(_, dataset)| dataset) }
}

/// `NpzFile[name]`: a peek at the magic, then the NPY member, or its bytes.
fn load_member(zip: &mut ZipReader, physical: &str) -> Result<NpyArray> {
    let magic = zip.open_member(physical)?.read(MAGIC.len())?;
    if magic.as_slice() != MAGIC { return Ok(bytes_scalar(zip.read(physical)?)); }
    let mut member = zip.open_member(physical)?;
    read_array(&mut member)
}

fn scalar_info(array: &NpyArray) -> Result<()> {
    if !array.shape.is_empty() || array.dtype.kind != crate::npdtype::Kind::Unicode {
        return Err(ArchiveError::value("figure info must be one scalar Unicode JSON document"));
    }
    Ok(())
}

/// `_parse_info(array)` then `_validate_current_info(info)`.
fn parse_info(array: &NpyArray) -> Result<Json> {
    scalar_info(array)?;
    let mut info = parse_metadata(&array.text(0)?)?;
    validate_info(&info)?;
    unpack_apparatus(&mut info)?;
    Ok(info)
}

/// An older file's metadata without parsing the lineage inside it: its text is cut out of
/// the document and kept. What no plain scan finds is parsed whole, and the parser judges it.
fn parse_info_apart(array: &NpyArray) -> Result<(Json, SavedLineage)> {
    scalar_info(array)?;
    let text = array.text(0)?;
    let Some(span) = object_path_span(&text, &["sections", LINEAGE_KEY]) else { return Ok((parse_info(array)?, SavedLineage::default())) };
    let mut info = parse_metadata(&[&text[..span.start], "null", &text[span.end..]].concat())?;
    validate_info(&info)?;
    let table = info.remove(APPARATUS_TABLE);
    let Json::Object(fields) = &mut info else { unreachable!() };
    let sections = &mut fields.iter_mut().find(|(name, _)| name == "sections").unwrap().1;
    sections.remove(LINEAGE_KEY);
    if let Some(table) = &table { restore_apparatus(table, sections, false)?; }
    Ok((info, SavedLineage(StoredLineage::Inline { lineage: text[span].to_owned(), table })))
}

/// `_validate_current_info(info)` but for its apparatus.
fn validate_info(info: &Json) -> Result<()> {
    if info.as_object().is_none() { return Err(ArchiveError::value("figure metadata root must be an object")); }
    let keys: &[&str] = if info.get(APPARATUS_TABLE).is_some() { &["schema", "name", "members", "sections", APPARATUS_TABLE] }
        else { &["schema", "name", "members", "sections"] };
    exact_keys(info, keys, "figure metadata")?;
    let schema = info.get("schema").unwrap();
    if schema.as_str() != Some(FIGURE_SCHEMA) { return Err(ArchiveError::value(format!("unsupported figure format {}", crate::json::py_repr(schema)))); }
    match info.get("name").unwrap() { Json::Str(name) if !name.is_empty() && !stripped(name) => {} _ => return Err(ArchiveError::value("figure metadata name must be non-empty text")) }
    if info.get("sections").unwrap().as_object().is_none() { return Err(ArchiveError::value("figure metadata sections must be an object")); }
    let members = match info.get("members").unwrap() { Json::Object(pairs) if !pairs.is_empty() => pairs, _ => return Err(ArchiveError::value("figure metadata members must be a non-empty object")) };
    for (key, descriptor) in members {
        if key.is_empty() || key == INFO_KEY { return Err(ArchiveError::value("figure member names must be non-empty, non-reserved text")); }
        if descriptor.as_object().is_none() { return Err(ArchiveError::value(format!("figure member {} descriptor must be an object", py_repr_str(key)))); }
        exact_keys(descriptor, &["dtype", "shape"], &format!("figure member {}", py_repr_str(key)))?;
        let Json::Str(dtype) = descriptor.get("dtype").unwrap() else { return Err(ArchiveError::value(format!("figure member {} dtype must be text", py_repr_str(key)))) };
        let parsed = crate::npdtype::from_str(dtype).map_err(|error| match error.kind {
            ErrorKind::Type => ArchiveError::value(format!("figure member {} dtype is invalid", py_repr_str(key))),
            _ => error,
        })?;
        if parsed.has_object() || parsed.has_fields() || parsed.str() != *dtype {
            return Err(ArchiveError::value(format!("figure member {} dtype is not canonical", py_repr_str(key))));
        }
        let valid_shape = matches!(descriptor.get("shape").unwrap(), Json::Array(sizes)
            if sizes.iter().all(|size| matches!(size, Json::Int(value) if *value >= 0) || matches!(size, Json::BigInt(text) if !text.starts_with('-'))));
        if !valid_shape { return Err(ArchiveError::value(format!("figure member {} shape must be nonnegative integers", py_repr_str(key)))); }
    }
    Ok(())
}

/// A shape tuple's `repr` from its Python ints.
fn tuple_repr(sizes: &[String]) -> String {
    match sizes.len() { 1 => format!("({},)", sizes[0]), _ => format!("({})", sizes.join(", ")) }
}

/// A plain `.npy` file `np.load` reads through `numpy.fromfile`.
struct FileReader { file: std::fs::File }

impl NpySource for FileReader {
    fn read(&mut self, n: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        (&mut self.file).take(n as u64).read_to_end(&mut out).map_err(|error| ArchiveError::os(&error, None))?;
        Ok(out)
    }
    fn is_file(&self) -> bool { true }
}

/// `read_archive(path)`: read once, returning metadata, members and the typed datasets.
pub fn read_archive(path: &Path) -> Result<FigureArchive> {
    let mut archive = read_figure(path, true)?;
    if let Some(lineage) = std::mem::take(&mut archive.lineage).read()? {
        let mut lineage = lineage;
        expand_events(&mut lineage)?;
        let Json::Object(fields) = &mut archive.info else { unreachable!() };
        fields.iter_mut().find(|(name, _)| name == "sections").unwrap().1.insert(LINEAGE_KEY, lineage);
    }
    Ok(archive)
}

/// What a figure's drawing reads: all of it but the lineage, which stays unparsed in `lineage`.
pub fn open_archive(path: &Path) -> Result<FigureArchive> { read_figure(path, false) }

fn read_figure(path: &Path, whole: bool) -> Result<FigureArchive> {
    let display = path.to_string_lossy().into_owned();
    let mut file = std::fs::File::open(path).map_err(|error| ArchiveError::io(&error, &display))?;
    let mut magic = Vec::with_capacity(6);
    (&mut file).take(6).read_to_end(&mut magic).map_err(|error| ArchiveError::os(&error, None))?;
    if magic.is_empty() { return Err(ArchiveError::new(ErrorKind::Eof, "No data left in file")); }
    file.seek(std::io::SeekFrom::Start(0)).map_err(|error| ArchiveError::os(&error, None))?;
    if !(magic.starts_with(b"PK\x03\x04") || magic.starts_with(b"PK\x05\x06")) {
        if magic == MAGIC {
            read_array(&mut FileReader { file })?;
            return Err(ArchiveError::type_error("'numpy.ndarray' object does not support the context manager protocol"));
        }
        return Err(ArchiveError::value("This file contains pickled (object) data. If you trust the file you can load it unsafely using the `allow_pickle=` keyword argument or `pickle.load()`."));
    }
    let mut zip = ZipReader::from_file(file)?;
    let mut zip_names: Vec<String> = zip.names().into_iter().map(str::to_owned).collect();
    let lineage_members = zip_names.iter().filter(|name| *name == LINEAGE_MEMBER).count();
    if lineage_members > 1 { return Err(ArchiveError::value(format!("figure contains duplicate NPZ members {}", py_repr_names(&[LINEAGE_MEMBER])))); }
    zip_names.retain(|name| name != LINEAGE_MEMBER);
    if zip_names.iter().any(|name| !name.ends_with(".npy")) { return Err(ArchiveError::value("figure NPZ may contain only NPY members")); }
    let names: Vec<&str> = zip_names.iter().map(|name| &name[..name.len() - 4]).collect();
    let mut counts: HashMap<&str, usize> = HashMap::with_capacity(names.len());
    for name in &names { *counts.entry(name).or_insert(0) += 1; }
    let duplicates: Vec<&str> = counts.iter().filter(|(_, count)| **count > 1).map(|(name, _)| *name).collect();
    if !duplicates.is_empty() { return Err(ArchiveError::value(format!("figure contains duplicate NPZ members {}", py_repr_names(&duplicates)))); }
    if !counts.contains_key(INFO_KEY) { return Err(ArchiveError::value(format!("figure carries no {INFO_KEY} document"))); }
    let info_member = load_member(&mut zip, &format!("{INFO_KEY}.npy"))?;
    let (info, lineage) = if lineage_members == 1 {
        let info = parse_info(&info_member)?;
        if info.get("sections").unwrap().get(LINEAGE_KEY).is_some() { return Err(ArchiveError::value("figure lineage is stored twice")); }
        (info, SavedLineage(StoredLineage::Member(zip.read(LINEAGE_MEMBER)?)))
    } else if whole { (parse_info(&info_member)?, SavedLineage::default()) } else { parse_info_apart(&info_member)? };
    drop(info_member);
    let members = info.get("members").unwrap().as_object().unwrap();
    let declared: HashSet<&str> = members.iter().map(|(key, _)| key.as_str()).collect();
    let missing: Vec<&str> = declared.iter().copied().filter(|key| !counts.contains_key(key)).collect();
    let extra: Vec<&str> = names.iter().copied().filter(|name| *name != INFO_KEY && !declared.contains(name)).collect();
    if !missing.is_empty() || !extra.is_empty() {
        return Err(ArchiveError::value(format!("figure NPZ members mismatch; missing={}, extra={}", py_repr_names(&missing), py_repr_names(&extra))));
    }
    let mut arrays = Vec::with_capacity(members.len());
    for (key, _) in members { arrays.push((key.clone(), load_member(&mut zip, &format!("{key}.npy"))?)); }
    for ((key, descriptor), (_, array)) in members.iter().zip(&arrays) {
        let expected: Vec<String> = descriptor.get("shape").unwrap().as_array().unwrap().iter().map(crate::json::py_repr).collect();
        let actual: Vec<String> = array.shape.iter().map(usize::to_string).collect();
        if actual != expected {
            return Err(ArchiveError::value(format!("figure member {} shape {} does not match metadata {}", py_repr_str(key), tuple_repr(&actual), tuple_repr(&expected))));
        }
        let dtype = descriptor.get("dtype").unwrap().as_str().unwrap();
        if array.dtype.str() != dtype {
            return Err(ArchiveError::value(format!("figure member {} dtype {} does not match metadata {}", py_repr_str(key), py_repr_str(&array.dtype.str()), py_repr_str(dtype))));
        }
    }
    let mut arrays = Members::new(arrays);
    let datasets = read_datasets(&info, &arrays)?;
    // A dataset's members cross into C-ordered buffers (`np.frombuffer(array.tobytes())`).
    for (name, _) in &datasets {
        let manifest = info.get("sections").unwrap().get("dataset").unwrap().get(name).unwrap();
        for member in manifest_array_keys(manifest) {
            if let Some(position) = arrays.index.get(&member) { arrays.entries[*position].1.fortran = false; }
        }
    }
    Ok(FigureArchive { info, arrays, datasets, lineage })
}

/// `_read_datasets(info, arrays)`.
fn read_datasets(info: &Json, arrays: &Members) -> Result<Vec<(String, ReadDataset)>> {
    let Some(raw) = info.get("sections").unwrap().get("dataset") else { return Ok(Vec::new()) };
    if raw.is_null() { return Ok(Vec::new()); }
    let Json::Object(entries) = raw else { return Err(ArchiveError::value("figure dataset section must be an object")) };
    let mut referenced: HashSet<String> = HashSet::new();
    let mut datasets = Vec::with_capacity(entries.len());
    for (name, manifest) in entries {
        if name.is_empty() { return Err(ArchiveError::value("figure dataset names must be non-empty text")); }
        if manifest.as_object().is_none() || manifest.get("values_key").and_then(Json::as_str) != Some(name.as_str()) {
            return Err(ArchiveError::value(format!("figure dataset {} must own its same-named array", py_repr_str(name))));
        }
        let keys = manifest_array_keys(manifest);
        if !keys.contains(name) || keys.iter().any(|member| member != name && !member.starts_with(&format!("{name}."))) {
            return Err(ArchiveError::value(format!("figure dataset {} uses non-canonical member names", py_repr_str(name))));
        }
        let duplicate: HashSet<&str> = keys.iter().filter(|key| referenced.contains(*key)).map(String::as_str).collect();
        if !duplicate.is_empty() {
            let duplicate: Vec<&str> = duplicate.into_iter().collect();
            return Err(ArchiveError::value(format!("figure datasets contain duplicate array reference {}", py_repr_names(&duplicate))));
        }
        referenced.extend(keys.iter().cloned());
        if let Some(member) = keys.iter().find(|member| arrays.get(member).is_none()) {
            return Err(ArchiveError::npz(format!("missing array {}", py_repr_str(member))));
        }
        datasets.push((name.clone(), snapshot_from_manifest(manifest, arrays)?));
    }
    Ok(datasets)
}
