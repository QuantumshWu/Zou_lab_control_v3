//! What remote clients read without the window's turn: the workspace's files
//! (confined to the workspace, v2 `lab_files`/`lab_artifact`), what plots can do
//! (v2 `lab_catalog`'s plot section), and the numbers of a published signal (v2
//! `lab_signal`: a page of them to look at, or all of them in a file for a
//! program) once the window's turn has taken what they are of (`remote::taken`).
//! Each answer comes from the file system, the Runtime or the plot crate's own
//! tables; nothing here changes the instrument.
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value, json};
use zlc_bus::catalog::ReadSignal;
use zlc_bus::door::ToolOutput;
use zlc_core::dataset::{DataBlock, Validity};
use zlc_core::restrict::Source;
use zlc_core::runtime::{Publication, Read, ReadKind, Runtime, SignalDescription, Storage};
use zlc_core::schema::{Axis, Coordinate, DatasetSchema, DomainRole, ValidityContract};
use zlc_core::AnyBuffer;

fn output(json: Value) -> ToolOutput { ToolOutput { json, png: None } }

/// `path` inside the workspace `root` (relative paths are read against it).
fn inside(root: &Path, path: &str) -> Result<PathBuf, String> {
    let root = root.canonicalize().map_err(|error| format!("The workspace {} cannot be read: {error}", root.display()))?;
    let chosen = Path::new(path);
    let joined = if chosen.is_absolute() { chosen.to_path_buf() } else { root.join(chosen) };
    let resolved = joined.canonicalize().map_err(|_| format!("No file or folder {path:?} in the workspace"))?;
    if !resolved.starts_with(&root) { return Err("Remote file access is limited to this experiment's workspace".into()); }
    Ok(resolved)
}

fn relative(root: &Path, path: &Path) -> String {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    path.strip_prefix(&root).unwrap_or(path).to_string_lossy().replace('\\', "/")
}

fn page(value: &Value, name: &str, default: u64, range: std::ops::RangeInclusive<u64>) -> Result<usize, String> {
    let chosen = value[name].as_u64().unwrap_or(default);
    if !range.contains(&chosen) { return Err(format!("{name} must be from {} to {}", range.start(), range.end())); }
    Ok(chosen as usize)
}

pub fn list_files(root: &Path, params: &Value) -> Result<ToolOutput, String> {
    let directory = params["directory"].as_str().unwrap_or(".");
    let offset = params["offset"].as_u64().unwrap_or(0) as usize;
    let limit = page(params, "limit", 100, 1..=200)?;
    let folder = inside(root, directory)?;
    if !folder.is_dir() { return Err(format!("{directory:?} is a file; read it with read_file")); }
    let mut entries: Vec<_> = std::fs::read_dir(&folder).map_err(|error| error.to_string())?.flatten().collect();
    entries.sort_by_key(|entry| entry.file_name().to_string_lossy().to_lowercase());
    let total = entries.len();
    let rows: Vec<Value> = entries.iter().skip(offset).take(limit).filter_map(|entry| {
        let metadata = entry.metadata().ok()?;
        let modified = metadata.modified().ok().and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok()).map(|age| age.as_secs());
        Some(json!({"path": relative(root, &entry.path()), "directory": metadata.is_dir(), "bytes": metadata.len(), "modified_unix_seconds": modified}))
    }).collect();
    Ok(output(json!({"directory": relative(root, &folder), "entries": rows, "offset": offset,
        "next_offset": (offset + limit < total).then_some(offset + limit), "total": total})))
}

/// The longest prefix of `bytes` (at most `limit`) that ends on a whole UTF-8 character.
fn utf8_page(bytes: &[u8], limit: usize) -> Result<&str, String> {
    let mut end = bytes.len().min(limit);
    while end > 0 && std::str::from_utf8(&bytes[..end]).is_err() { end -= 1; }
    if end == 0 && !bytes.is_empty() { return Err("limit is too small for the next UTF-8 character".into()); }
    Ok(std::str::from_utf8(&bytes[..end]).expect("checked"))
}

/// Large metadata kept readable: deep objects as their keys, long lists as their count and first rows.
fn compact(value: &Value, depth: usize) -> Value {
    match value {
        Value::Object(object) if depth >= 8 => json!({"keys": object.keys().collect::<Vec<_>>()}),
        Value::Object(object) => Value::Object(object.iter().map(|(key, item)| (key.clone(), compact(item, depth + 1))).collect()),
        Value::Array(items) if items.len() > 40 => json!({"count": items.len(), "first": items.iter().take(8).map(|item| compact(item, depth + 1)).collect::<Vec<_>>()}),
        Value::Array(items) => Value::Array(items.iter().map(|item| compact(item, depth + 1)).collect()),
        other => other.clone(),
    }
}

const TEXT: &[&str] = &["json", "txt", "md", "log", "csv", "tsv"];

pub fn read_file(root: &Path, params: &Value) -> Result<ToolOutput, String> {
    let path = params["path"].as_str().ok_or("path is required")?;
    let offset = params["offset"].as_u64().unwrap_or(0) as usize;
    let limit = page(params, "limit", 16000, 1..=32000)?;
    let file = inside(root, path)?;
    if file.is_dir() { return Err(format!("{path:?} is a folder; list it with list_files")); }
    let size = file.metadata().map_err(|error| error.to_string())?.len();
    let shown = relative(root, &file);
    let suffix = file.extension().map(|suffix| suffix.to_string_lossy().to_lowercase()).unwrap_or_default();
    match suffix.as_str() {
        "npz" => npz(&file, &shown, size, offset, limit, params["section"].as_str()),
        "png" | "jpg" | "jpeg" => {
            if size > 16 << 20 { return Err("The picture exceeds 16 MiB".into()); }
            let bytes = std::fs::read(&file).map_err(|error| error.to_string())?;
            Ok(ToolOutput { json: json!({"path": shown, "bytes": size}), png: Some(bytes) })
        }
        _ if TEXT.contains(&suffix.as_str()) => {
            use std::io::{Read as _, Seek, SeekFrom};
            let mut stream = std::fs::File::open(&file).map_err(|error| error.to_string())?;
            stream.seek(SeekFrom::Start(offset as u64)).map_err(|error| error.to_string())?;
            let mut raw = Vec::with_capacity(limit);
            stream.take(limit as u64).read_to_end(&mut raw).map_err(|error| error.to_string())?;
            let text = utf8_page(&raw, limit)?;
            let end = offset + text.len();
            Ok(output(json!({"path": shown, "offset": offset, "next_offset": ((end as u64) < size).then_some(end),
                "total_bytes": size, "text": text})))
        }
        _ => Ok(output(json!({"path": shown, "bytes": size, "note": "A binary file; read_file reads text, pictures and .npz archives"}))),
    }
}

fn npz(file: &Path, shown: &str, size: u64, offset: usize, limit: usize, section: Option<&str>) -> Result<ToolOutput, String> {
    // The lineage is the file's whole causal history: read when it is what is asked for.
    let read = if section.is_none_or(|name| name == "lineage") { zlc_archive::read_archive(file) } else { zlc_archive::open_archive(file) };
    let mut summary = match read {
        Ok(archive) => {
            let mut info = archive.info.to_serde();
            if archive.lineage.is_present() { info["sections"]["lineage"] = Value::Null; }
            let names: Vec<String> = info["sections"].as_object().map(|sections| sections.keys().cloned().collect()).unwrap_or_default();
            let sections = match section {
                Some(name) => json!({name: info["sections"].get(name).ok_or_else(|| format!("No section {name:?}; sections: {}", names.join(", ")))?}),
                None => info["sections"].clone(),
            };
            let datasets: Map<String, Value> = archive.datasets.iter().map(|(key, dataset)| {
                let schema = dataset.snapshot.schema();
                (key.clone(), json!({"shape": schema.physical_shape(), "dtype": dtype(schema), "acquired_cells": dataset.snapshot.written_cells(),
                    "total_cells": dataset.snapshot.total_cells(), "schema": compact(&zlc_archive::tree::schema_tree(schema).to_serde(), 0),
                    "ref": {"block_id": dataset.reference.block_id, "stream_generation": dataset.reference.stream_generation, "revision": dataset.reference.revision}}))
            }).collect();
            json!({"path": shown, "format": info["schema"], "name": info["name"], "section_names": names, "sections": compact(&sections, 0),
                   "datasets": datasets, "array_members": members(archive.arrays.iter().map(|(name, array)| (name.as_str(), array)))})
        }
        // Another NumPy archive (a Science Context, a calibration's arrays): its members.
        Err(figure) => {
            if size > 256 << 20 { return Err(format!("Not a Figure archive ({figure}), and too large to list")); }
            let mut zip = zlc_archive::zip::ZipReader::open(file).map_err(|error| format!("Not a NumPy archive: {error}"))?;
            let names: Vec<String> = zip.names().into_iter().map(str::to_owned).collect();
            let mut arrays = Vec::new();
            for name in names {
                let mut member = zip.open_member(&name).map_err(|error| error.to_string())?;
                let array = zlc_archive::npy::read_array(&mut member).map_err(|error| format!("{name}: {error}"))?;
                arrays.push((name.trim_end_matches(".npy").to_owned(), array));
            }
            json!({"path": shown, "format": "npz", "note": format!("Not a Figure archive: {figure}"),
                   "array_members": members(arrays.iter().map(|(name, array)| (name.as_str(), array)))})
        }
    };
    let encoded = serde_json::to_string(&summary).map_err(|error| error.to_string())?;
    if offset > 0 || encoded.len() > limit {
        let bytes = encoded.as_bytes();
        let start = offset.min(bytes.len());
        let text = utf8_page(&bytes[start..], limit)?;
        let end = start + text.len();
        summary = json!({"path": shown, "format": summary["format"], "name": summary["name"], "section_names": summary["section_names"],
            "offset": start, "next_offset": (end < bytes.len()).then_some(end), "total_bytes": bytes.len(), "text": text,
            "note": "This summary is longer than limit: its JSON text a page at a time (or ask for one section)."});
    }
    Ok(output(summary))
}

fn members<'a>(arrays: impl Iterator<Item = (&'a str, &'a zlc_archive::NpyArray)>) -> Value {
    Value::Object(arrays.map(|(name, array)| {
        let mut row = json!({"shape": array.shape, "dtype": array.dtype.str()});
        // A short text member (metadata) is shown as written.
        if let (true, Ok(text)) = (array.shape.is_empty(), array.text(0)) {
            if text.len() <= 2000 { row["text"] = json!(text); }
        }
        (name.to_owned(), row)
    }).collect())
}

fn dtype(schema: &DatasetSchema) -> String { format!("{:?}", schema.dtype()).to_lowercase() }

fn half(bits: u16) -> f64 {
    let (sign, exponent, fraction) = (if bits >> 15 == 1 { -1.0 } else { 1.0 }, (bits >> 10) & 0x1f, f64::from(bits & 0x3ff));
    sign * match exponent {
        0 => fraction * 2f64.powi(-24),
        31 => if fraction == 0.0 { f64::INFINITY } else { f64::NAN },
        _ => (1.0 + fraction / 1024.0) * 2f64.powi(i32::from(exponent) - 15),
    }
}

/// A number, or null where it is none.
fn number(value: f64) -> Value { if value.is_finite() { json!(value) } else { Value::Null } }

/// A number of single precision by the digits that tell it from its neighbours: 8.132, not 8.131999969482422.
fn single(value: f32) -> Value { number(value.to_string().parse().unwrap_or(f64::from(value))) }

/// One stored value as JSON: non-finite numbers are null, complex is [real, imaginary].
fn value_at(buffer: &AnyBuffer, index: usize) -> Value {
    match buffer {
        AnyBuffer::Bool(v) => json!(v.as_slice()[index]),
        AnyBuffer::U8(v) => json!(v.as_slice()[index]), AnyBuffer::I8(v) => json!(v.as_slice()[index]),
        AnyBuffer::U16(v) => json!(v.as_slice()[index]), AnyBuffer::I16(v) => json!(v.as_slice()[index]),
        AnyBuffer::U32(v) => json!(v.as_slice()[index]), AnyBuffer::I32(v) => json!(v.as_slice()[index]),
        AnyBuffer::U64(v) => json!(v.as_slice()[index]), AnyBuffer::I64(v) => json!(v.as_slice()[index]),
        AnyBuffer::F16(v) => single(half(v.as_slice()[index].to_bits()) as f32),
        AnyBuffer::F32(v) => single(v.as_slice()[index]), AnyBuffer::F64(v) => number(v.as_slice()[index]),
        AnyBuffer::C64(v) => { let c = v.as_slice()[index]; json!([single(c.re), single(c.im)]) }
        AnyBuffer::C128(v) => { let c = v.as_slice()[index]; json!([number(c.re), number(c.im)]) }
    }
}

fn coordinate(value: Option<Coordinate>) -> Value {
    match value {
        Some(Coordinate::Integer(value)) => i64::try_from(value).map_or_else(|_| json!(value.to_string()), |value| json!(value)),
        Some(Coordinate::Real(value)) if value.is_finite() => json!(value),
        Some(Coordinate::Text(text)) => json!(text.as_ref()),
        _ => Value::Null,
    }
}

/// Where on an axis a value is: by the label it has there, else by the coordinate.
fn place(axis: &Axis, code: Option<usize>) -> Value {
    let Some(code) = code else { return Value::Null };
    axis.labels().map_or_else(|| coordinate(axis.coordinate(code)), |labels| json!(labels[code].as_ref()))
}

/// The validity of the value of `block` in its Repeat × Point row `rp` and Cell `cell`: a flag is for one component of
/// the row, or for all of it (no component is named).
fn valid_at(block: &DataBlock, rp: usize, cell: usize) -> bool {
    match block.validity() {
        Validity::Uniform(flag) => *flag,
        Validity::Mask(mask) => {
            let ids: &[Arc<str>] = match block.schema().value().validity() { ValidityContract::Value => &[], ValidityContract::Components(ids) => ids };
            let domain = block.schema().domain(DomainRole::Cell);
            let (mut index, mut stride) = (0, 1);
            for id in ids.iter().rev() {
                let length = domain.axis(id).map_or(1, |axis| axis.len());
                index += domain.mapping(id).and_then(|mapping| mapping.code(cell)).unwrap_or(0) * stride;
                stride *= length;
            }
            mask.as_slice()[rp * stride + index]
        }
    }
}

/// What a client asks of a signal, or why that is to be had of none.
pub fn asked(params: &Value) -> Result<ReadSignal, String> {
    let mut asked: ReadSignal = serde_json::from_value(params.clone()).map_err(|error| error.to_string())?;
    if let Some(path) = &asked.path {
        if asked.offset.is_some() || asked.limit.is_some() { return Err("offset and limit are for a page of the numbers; path writes all of them".into()); }
        if !Path::new(path).extension().is_some_and(|suffix| suffix.eq_ignore_ascii_case("npz")) {
            return Err(format!("A signal's data is written as a NumPy archive: {path} does not end in .npz"));
        }
    }
    asked.limit = Some(page(params, "limit", 500, 1..=2000)? as u64);
    Ok(asked)
}

/// The run that publishes the signal, only `generation` where that is named, and its latest publication. `failed`: why who
/// is to publish it does not, where that says so.
pub fn latest(runtime: &Runtime, asked: &ReadSignal, failed: &dyn Fn(&str) -> Option<String>) -> Result<(SignalDescription, Arc<Publication>), String> {
    let name = asked.signal.as_str();
    let held = runtime.signals().into_iter().find(|held| *held.signal == *name && held.published);
    if asked.generation.as_ref().is_some_and(|named| held.as_ref().is_none_or(|held| held.generation.id().as_uuid().to_string() != *named)) {
        return Err("This signal's run is no longer that generation; read the current one before using this result".into());
    }
    let held = held.ok_or_else(|| format!("{name} has not published{}", failed(name).map_or_else(|| " (list_signals names the signals)".into(), |why| format!(": {why}"))))?;
    let latest = runtime.read_latest(&held.generation, name).map_err(|error| format!("{name}: {error}"))?;
    Ok((held, latest))
}

/// What a client reads of a signal, held as it stood: its numbers are told of that (`told`), which takes the longer the
/// more there are. `sealed`: its run had ended; `note`: what is said beside it.
pub struct Taken { asked: ReadSignal, read: Read, sealed: bool, note: Option<String> }

impl Taken {
    /// Of the latest publication, that; or with `dataset` all the core holds of its run. Where a dataset is what is
    /// published (an opened Figure's), the latest publication is that.
    pub fn of(runtime: &Runtime, asked: ReadSignal, (run, latest): (SignalDescription, Arc<Publication>)) -> Result<Self, String> {
        let name = asked.signal.as_str();
        let read = if asked.dataset != Some(true) { Read::from_event(latest) }
            else if latest.canonical().is_some() { Read::from_canonical(latest) }
            else if run.history_capacity > 1 {
                Read::from_window(runtime.read_retained(&run.generation, name).map_err(|error| format!("{name}: {error}"))?)
            } else if latest.storage() == Storage::Latest {
                return Err(format!("{name} keeps no history: a panel reading a window of it retains one; read its latest publication without dataset"));
            } else { Read::from_event(latest) };
        let note = crate::remote::stale(runtime, name).filter(|_| asked.generation.is_none());
        Ok(Self { asked, read, sealed: run.sealed, note })
    }

    /// Its numbers: all of them in a file (a relative path is from `root`), or a page of them.
    pub fn told(&self, root: &Path) -> Result<ToolOutput, String> {
        match &self.asked.path { Some(path) => file(self, &root.join(path)), None => table(self) }
    }
}

/// Which publication of which run was read, and what its axes and its value are.
fn described(of: &Taken, schema: &DatasetSchema) -> Value {
    let key = of.read.key();
    let whole = of.asked.dataset == Some(true) || matches!(of.read.kind(), ReadKind::Canonical(_));
    let mut said = json!({"signal": of.asked.signal, "generation": key.generation.as_uuid().to_string(), "revision": key.revision, "ordinal": key.ordinal,
        "scope": if whole { "dataset" } else { "publication" }, "sealed": of.sealed, "shape": schema.physical_shape(),
        "schema": crate::remote::schema_json(schema)});
    if let Some(note) = &of.note { said["note"] = json!(note); }
    said
}

/// All of what was read in the new file `path` for a program, as a saved Figure's archive holds its data; what it is,
/// without the numbers.
fn file(of: &Taken, path: &Path) -> Result<ToolOutput, String> {
    let there = || format!("Nothing was written: {} already exists. Give another name.", path.display());
    if path.exists() { return Err(there()); }
    let written = zlc_plot::figure::write_data_file(&of.read, &of.asked.signal, path)
        .map_err(|error| if path.exists() { there() } else { format!("{}: {}", of.asked.signal, error.message) })?;
    let mut said = described(of, Source::of_read(&of.read)?.schema());
    said["bytes"] = json!(std::fs::metadata(&written).map_err(|error| error.to_string())?.len());
    said["saved"] = json!([written.display().to_string()]);
    Ok(output(said))
}

/// A page of what was read as a table. Its rows run along the innermost dimension that has more than one place; what
/// stands on the other axes is said once a row, and what runs along every row alike once. A number that cannot be used is
/// none: not taken yet, not valid, not finite.
fn table(of: &Taken) -> Result<ToolOutput, String> {
    let (asked, limit) = (&of.asked, of.asked.limit.expect("as it was asked") as usize);
    let source = Source::of_read(&of.read)?;
    let schema = source.schema().clone();
    let (repeats, points, cells) = (schema.domain(DomainRole::Repeat).size(), schema.domain(DomainRole::Point).size(), schema.domain(DomainRole::Cell).size());
    let total = repeats * points * cells;
    // A page is whole rows, or a piece of one that is longer.
    let offset = (asked.offset.unwrap_or(0) as usize).min(total);
    let width = schema.physical_shape().iter().rev().copied().find(|size| *size > 1).unwrap_or(1);
    let (into, whole) = (offset % width, offset % width == 0 && limit >= width);
    let along = if whole { width } else { limit.min(width - into) };
    let end = total.min(offset + if whole { limit / width * width } else { along });
    let starts: Vec<usize> = (offset..end).step_by(along).collect();
    // Where each Repeat × Point row of this page is stored: (block, its origin, its points).
    let segments: Vec<([usize; 2], Arc<DataBlock>)> = match &source {
        Source::Dense(block) => vec![([0, 0], block.clone())],
        Source::Placed { segments, .. } => segments.clone(),
    };
    let rows: std::collections::BTreeSet<usize> = (offset..end).map(|index| index / cells).collect();
    let mut stored: HashMap<usize, usize> = HashMap::new();
    for (position, (origin, block)) in segments.iter().enumerate() {
        let extent = [block.schema().domain(DomainRole::Repeat).size(), block.schema().domain(DomainRole::Point).size()];
        for row in rows.range(origin[0] * points..(origin[0] + extent[0]) * points) {
            let p = row % points;
            if p >= origin[1] && p < origin[1] + extent[1] { stored.insert(*row, position); }
        }
    }
    // A value and its error, if the value can be used.
    let taken = |index: usize| {
        let (row, cell) = (index / cells, index % cells);
        let (origin, block) = &segments[*stored.get(&row)?];
        let local_row = (row / points - origin[0]) * block.schema().domain(DomainRole::Point).size() + (row % points - origin[1]);
        let local = local_row * cells + cell;
        valid_at(block, local_row, cell).then(|| (value_at(block.values(), local), block.sigma().map(|errors| errors.as_slice()[local])))
    };
    let mut table: Vec<Value> = starts.iter().map(|start| {
        let held: Vec<_> = (*start..start + along).map(taken).collect();
        let mut row = json!({"coordinates": [], "values": held.iter().map(|value| value.as_ref().map(|(value, _)| value)).collect::<Vec<_>>()});
        if held.iter().flatten().any(|(_, error)| error.is_some()) {
            row["sigma"] = held.iter().map(|value| value.as_ref().and_then(|(_, error)| *error).map_or(Value::Null, |error| single(error as f32))).collect();
        }
        row
    }).collect();
    let (mut row_axes, mut columns) = (Vec::new(), Map::new());
    let axes: Vec<(DomainRole, &Arc<Axis>)> = [DomainRole::Repeat, DomainRole::Point, DomainRole::Cell].into_iter()
        .flat_map(|role| schema.domain(role).axes().iter().map(move |axis| (role, axis))).collect();
    for (role, axis) in &axes {
        let mapping = schema.domain(*role).mapping(axis.id());
        let at = |index: usize| match role { DomainRole::Repeat => index / cells / points, DomainRole::Point => index / cells % points, DomainRole::Cell => index % cells };
        let places: Vec<Vec<Value>> = starts.iter().map(|start| (*start..start + along).map(|index| place(axis, mapping.and_then(|mapping| mapping.code(at(index))))).collect()).collect();
        let runs = |row: &[Value]| row.iter().any(|place| *place != row[0]);
        // Two axes may have one name: then each goes by its id.
        let name = if axes.iter().filter(|(_, other)| other.name() == axis.name()).count() == 1 { axis.name() } else { axis.id() };
        if places.first().is_some_and(|first| runs(first) && places.iter().all(|row| row == first)) {
            columns.insert(name.to_owned(), json!(places[0]));
        } else {
            row_axes.push(name);
            for (row, places) in table.iter_mut().zip(places) {
                let place = if runs(&places) { Value::Array(places) } else { places[0].clone() };
                row["coordinates"].as_array_mut().expect("a list").push(place);
            }
        }
    }
    let mut said = described(of, &schema);
    for (key, value) in [("offset", json!(offset)), ("next_offset", json!((end < total).then_some(end))), ("total", json!(total)),
                         ("row_axes", json!(row_axes)), ("columns", Value::Object(columns)), ("rows", Value::Array(table))] { said[key] = value; }
    Ok(output(said))
}

pub fn plot_catalog(params: &Value) -> Result<ToolOutput, String> {
    use zlc_plot::configuration::{semantics, spec, HANDLERS};
    let details = params["details"] == true;
    let kinds: Vec<Value> = HANDLERS.iter().filter(|handler| handler.board.is_some()).map(|handler| json!({
        "kind": handler.kind.value(), "label": handler.display_name, "semantic_fields": handler.semantic_fields,
        "fit_target": handler.fit_target.map(|target| target.value()), "record_input": handler.record_input})).collect();
    let models: Vec<Value> = zlc_plot::fit::builtin_fit_models().iter().map(|model| {
        let mut row = json!({"model_id": model.model_id, "label": model.display_name, "targets": model.targets.iter().map(|target| target.value()).collect::<Vec<_>>(),
                             "headline": model.headline, "parameters": model.parameters.iter().map(|parameter| parameter.name.clone()).collect::<Vec<_>>()});
        if details {
            row["formula"] = json!(model.formula);
            row["parameters"] = Value::Array(model.parameters.iter().map(|parameter| json!({"name": parameter.name, "symbol": parameter.symbol,
                "label": parameter.display_label, "domain": format!("{:?}", parameter.domain), "unit": format!("{:?}", parameter.unit_relation)})).collect());
        }
        row
    }).collect();
    Ok(output(json!({"kinds": kinds, "facet_cell_kinds": spec::GRID_CELL_KINDS.iter().map(|kind| kind.value()).collect::<Vec<_>>(),
        "axis_roles": spec::Role::ALL.iter().map(|role| role.name()).collect::<Vec<_>>(),
        "other_fates": [semantics::FATE_REDUCE, semantics::FATE_POOL, "a scope pin (the semantic control's choices)"],
        "reductions": zlc_plot::kinds::Reduction::ALL.iter().map(|reduction| reduction.value()).collect::<Vec<_>>(),
        "sizes": zlc_plot::layout::PANEL_PRESETS.iter().map(|preset| preset.0).collect::<Vec<_>>(), "fit_models": models,
        "bound": "A panel's own controls (get_state {panel}) list the axes, choices and compatible fit models of its signal."})))
}

/// `read_signal` as whoever asks is answered while nothing is owed.
#[cfg(test)]
pub fn read_signal(runtime: &Runtime, root: &Path, params: &Value) -> Result<ToolOutput, String> {
    use crate::remote::Turn;
    crate::remote::taken(runtime, params, &runtime.moment(params["signal"].as_str().unwrap()), &|_| None, &|_| None)
        .map_err(|turn| match turn { Turn::Later(why) | Turn::Never(why) => why, Turn::Now => unreachable!() })?.told(root)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zlc_core::runtime::{Bundle, Declaration, Input};
    use zlc_core::schema::{Axis, Coordinates, Domain, ValueSchema};
    use zlc_core::{DType, OwnedBuffer};

    const FRAMES: &str = "@logic/camera/frames";

    /// Frames of `size` × `size` pixels, `shots` of them.
    fn schema(shots: usize, size: usize) -> Arc<DatasetSchema> {
        let axis = |name: &str, role: &str, size: usize| Axis::new(name.into(), name.into(), role.into(), Coordinates::Index { origin: 0, len: size }, None, None, None, None).unwrap();
        DatasetSchema::new(Domain::dense(vec![shots], vec![axis("shot", "repeat", shots)]).unwrap(), Domain::new(vec![1], vec![], vec![]).unwrap(),
            Domain::dense(vec![size, size], vec![axis("y", "coordinate", size), axis("x", "coordinate", size)]).unwrap(),
            ValueSchema::new(DType::U16, Some("count".into()), None, ValidityContract::Value).unwrap()).unwrap()
    }

    /// A finite run of `shots` frames with two of them taken, each full of its number (from 1).
    fn camera(shots: usize, size: usize) -> Runtime {
        let runtime = Runtime::new();
        let run = runtime.begin("camera", vec![Declaration { signal: FRAMES.into(), schema: schema(shots, size), storage: Storage::Finite }], json!({"exposure": 0.1})).unwrap();
        for shot in 0..2usize {
            let data = DataBlock::new(schema(1, size), OwnedBuffer::from_vec(vec![shot as u16 + 1; size * size]).into(), Validity::Uniform(true), None).unwrap();
            runtime.commit(&run, &Bundle { inputs: vec![Input::Event { signal: FRAMES.into(), ordinal: shot as u64, data, origin: Some([shot, 0]), shot_time: None }],
                metadata: json!({}), parents: vec![] }).unwrap();
        }
        runtime
    }

    #[test]
    fn a_whole_signal_is_the_dataset_so_far_or_its_latest_publication() {
        let runtime = camera(3, 2);
        let root = std::env::temp_dir().join(format!("zlc-whole-signal-{}", std::process::id()));
        let ask = |params: Value| read_signal(&runtime, &root, &params).map(|said| said.json);
        let values = |archive: &zlc_archive::FigureArchive| { let data = archive.array("data").unwrap();
            (data.shape.clone(), data.data_bytes().chunks(2).map(|pair| u16::from_le_bytes([pair[0], pair[1]])).collect::<Vec<_>>()) };
        // Its folder is made as `save` makes one; what is told of the file is what a page of it says it is.
        let said = ask(json!({"signal": FRAMES, "dataset": true, "path": "data/today/all.npz"})).unwrap();
        let file = PathBuf::from(said["saved"][0].as_str().unwrap());
        assert_eq!((file.file_name().unwrap().to_str().unwrap(), said["bytes"].as_u64().unwrap()), ("all.npz", file.metadata().unwrap().len()));
        assert_eq!((said["shape"].clone(), said["scope"].clone(), said["schema"]["cell"][0]["name"].clone(), said.get("rows")),
                   (json!([3, 1, 2, 2]), json!("dataset"), json!("y"), None));
        // The shot not taken yet is there, and says so.
        let dataset = zlc_archive::read_archive(&file).unwrap();
        assert_eq!(values(&dataset), (vec![3, 1, 2, 2], vec![1, 1, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0]));
        let held = &dataset.dataset("data").unwrap().snapshot;
        assert_eq!((held.written_cells(), held.total_cells()), (2, 3));
        assert_eq!(dataset.info.to_serde()["sections"]["lineage"]["nodes"][0]["record"], json!({"exposure": 0.1}), "how it was taken");
        ask(json!({"signal": FRAMES, "path": root.join("last.npz")})).unwrap();
        assert_eq!(values(&zlc_archive::read_archive(&root.join("last.npz")).unwrap()), (vec![1, 1, 2, 2], vec![2, 2, 2, 2]));
        // Nothing is written over, and nothing is written of what is not there.
        for (params, why) in [(json!({"signal": FRAMES, "path": "last.npz"}), "last.npz already exists"), (json!({"signal": FRAMES, "path": "last.csv"}), "does not end in .npz"),
                              (json!({"signal": FRAMES, "path": "page.npz", "limit": 5}), "path writes all of them"), (json!({"signal": "@logic/none/frames", "path": "none.npz"}), "has not published"),
                              (json!({"signal": FRAMES, "generation": "another", "path": "none.npz"}), "no longer that generation")] {
            assert!(ask(params).unwrap_err().contains(why), "{why}");
        }
        assert_eq!(values(&zlc_archive::read_archive(&root.join("last.npz")).unwrap()).1, [2, 2, 2, 2]);
        let mut left: Vec<String> = std::fs::read_dir(&root).unwrap().map(|entry| entry.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, ["data", "last.npz"]);
        std::fs::remove_dir_all(&root).unwrap();
        // What an opened Figure publishes is its dataset, and has no latest shot beside it: that is read, asked for or not.
        let figure = runtime.begin("figure", vec![Declaration { signal: "@figure/1/data".into(), schema: held.schema().clone(), storage: Storage::Snapshot }], json!({})).unwrap();
        runtime.commit(&figure, &Bundle { inputs: vec![Input::Dataset { signal: "@figure/1/data".into(), ordinal: None, snapshot: held.clone() }], metadata: json!({}), parents: vec![] }).unwrap();
        let shown = ask(json!({"signal": "@figure/1/data"})).unwrap();
        assert_eq!((shown["scope"].clone(), shown["shape"].clone(), shown["total"].clone()), (json!("dataset"), json!([3, 1, 2, 2]), json!(12)));
        assert_eq!(shown, ask(json!({"signal": "@figure/1/data", "dataset": true})).unwrap());
        // The third shot was not taken: one flag for all of its pixels.
        assert_eq!(shown["rows"].as_array().unwrap().iter().map(|row| row["values"].clone()).collect::<Vec<_>>(),
                   [json!([1, 1]), json!([1, 1]), json!([2, 2]), json!([2, 2]), json!([null, null]), json!([null, null])]);
    }

    /// What is kept of a node that runs until stopped is read as it stands, however long the window it is kept for.
    #[test]
    fn the_shots_kept_of_a_monitor_are_read_before_its_window_is_full() {
        let runtime = Runtime::new();
        let run = runtime.begin("camera", vec![Declaration { signal: FRAMES.into(), schema: schema(1, 1), storage: Storage::Latest }], json!({})).unwrap();
        let shot = |ordinal: u64| {
            let data = DataBlock::new(schema(1, 1), OwnedBuffer::from_vec(vec![ordinal as u16]).into(), Validity::Uniform(true), None).unwrap();
            runtime.commit(&run, &Bundle { inputs: vec![Input::Event { signal: FRAMES.into(), ordinal, data, origin: None, shot_time: None }], metadata: json!({}), parents: vec![] }).unwrap();
        };
        let read = || read_signal(&runtime, Path::new("."), &json!({"signal": FRAMES, "dataset": true})).map(|said| said.json);
        shot(7);
        assert!(read().unwrap_err().contains("keeps no history"));
        let _window = runtime.retain_history(&run, FRAMES, 4096).unwrap();
        for ordinal in [8, 10] { shot(ordinal); }
        let said = read().unwrap();
        assert_eq!((said["scope"].clone(), said["total"].clone(), said["rows"][0]["values"].clone()), (json!("dataset"), json!(4), json!([7, 8, null, 10])), "{said}");
    }

    fn table(runtime: &Runtime, params: Value) -> [Value; 5] {
        let mut said = read_signal(runtime, Path::new("."), &params).unwrap().json;
        ["row_axes", "columns", "rows", "offset", "next_offset"].map(|key| said[key].take())
    }

    #[test]
    fn a_page_of_numbers_is_a_table() {
        // Frames: a row of pixels each, the shot not taken yet all none.
        let runtime = camera(3, 2);
        let row = |shot: usize, y: usize, value: Value| json!({"coordinates": [shot, y], "values": [value, value]});
        assert_eq!(table(&runtime, json!({"signal": FRAMES, "dataset": true})), [json!(["shot", "y"]), json!({"x": [0, 1]}),
            json!([row(0, 0, json!(1)), row(0, 1, json!(1)), row(1, 0, json!(2)), row(1, 1, json!(2)), row(2, 0, Value::Null), row(2, 1, Value::Null)]), json!(0), Value::Null]);
        // A page is as many whole rows as its limit holds; of a row that is longer, or begun, a piece.
        let page = |offset: usize, limit: usize| { let [_, columns, rows, _, next] = table(&runtime, json!({"signal": FRAMES, "dataset": true, "offset": offset, "limit": limit}));
            (columns["x"].clone(), rows.as_array().unwrap().iter().map(|row| row["values"].as_array().unwrap().len()).collect::<Vec<_>>(), next) };
        assert_eq!(page(4, 5), (json!([0, 1]), vec![2, 2], json!(8)));
        assert_eq!(page(4, 1), (Value::Null, vec![1], json!(5)), "one place: a coordinate of its row");
        assert_eq!(page(5, 100), (Value::Null, vec![1], json!(6)));
        assert_eq!(page(12, 5), (Value::Null, vec![], Value::Null));
    }

    /// Numbers with errors at labelled places: what has no use is none, and an axis of one place is said by the rows.
    #[test]
    fn a_tables_rows_run_along_the_innermost_axis_with_places() {
        let axis = |id: &str, name: &str, coordinates: Coordinates, labels: Option<Vec<Arc<str>>>| Axis::new(id.into(), name.into(), "scan-point".into(), coordinates, None, None, labels, None).unwrap();
        let place = |id: &str, name: &str, len: usize| axis(id, name, Coordinates::Index { origin: 0, len }, None);
        let schema = DatasetSchema::new(Domain::dense(vec![1], vec![place("scan.repeat", "repeat", 1)]).unwrap(),
            Domain::dense(vec![2, 3], vec![axis("pair", "pair", Coordinates::Index { origin: 0, len: 2 }, Some(vec!["0 → 1".into(), "1 → 2".into()])),
                axis("scan.hold", "hold", Coordinates::Values(vec![Coordinate::Real(0.5), Coordinate::Real(1.0), Coordinate::Real(2.0)].into()), None)]).unwrap(),
            Domain::dense(vec![1], vec![place("source.repeat", "repeat", 1)]).unwrap(), ValueSchema::new(DType::F32, None, None, ValidityContract::Value).unwrap()).unwrap();
        let runtime = Runtime::new();
        let run = runtime.begin("survival", vec![Declaration { signal: FRAMES.into(), schema: schema.clone(), storage: Storage::Finite }], json!({})).unwrap();
        let data = DataBlock::new(schema, OwnedBuffer::from_vec(vec![8.132_f32, 0.1, f32::NAN, 3.0, 4.0, 5.0]).into(), Validity::Mask(OwnedBuffer::from_vec(vec![true, true, true, true, false, true])),
            Some(OwnedBuffer::from_vec(vec![0.1, 0.2, 0.3, f64::NAN, 0.5, 0.6]))).unwrap();
        runtime.commit(&run, &Bundle { inputs: vec![Input::Event { signal: FRAMES.into(), ordinal: 0, data, origin: Some([0, 0]), shot_time: None }], metadata: json!({}), parents: vec![] }).unwrap();
        assert_eq!(table(&runtime, json!({"signal": FRAMES}))[..3], [json!(["scan.repeat", "pair", "source.repeat"]), json!({"hold": [0.5, 1.0, 2.0]}),
            json!([{"coordinates": [0, "0 → 1", 0], "values": [8.132, 0.1, null], "sigma": [0.1, 0.2, 0.3]},
                   {"coordinates": [0, "1 → 2", 0], "values": [3.0, null, 5.0], "sigma": [null, null, 0.6]}])]);
    }
}
