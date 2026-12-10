//! Canonical scan authoring: dormant input banks remain authored data; only
//! the selected banks compile. No device access or Cartesian expansion occurs.
//! Each value plays on its port's domain, as the port's owner states it beside
//! the plan (`ports`).
use std::collections::{BTreeMap, HashMap, HashSet};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};
use std::sync::Arc;
use zlc_core::decimal::Decimal;
use zlc_core::scan::{AxisSpec, Plan, PlanSpec, Result, number_key};
use zlc_core::units::{DEFAULT_UNITS, Unit};
use zlc_pulse::domain::{Domain, Grid, Places, Ties};
use zlc_pulse::exact::Decimal as Exact;

const MAX_RANGE_POINTS: usize = 100_000;

struct Strict(Value);
impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(decoder: D) -> std::result::Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Strict;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("strict JSON") }
            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Strict, E> { Ok(Strict(v.into())) }
            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Strict, E> { Ok(Strict(v.into())) }
            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Strict, E> { Ok(Strict(v.into())) }
            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Strict, E> {
                serde_json::Number::from_f64(v).map(|v| Strict(Value::Number(v))).ok_or_else(|| E::custom("numbers must be finite"))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Strict, E> { Ok(Strict(v.into())) }
            fn visit_unit<E: de::Error>(self) -> std::result::Result<Strict, E> { Ok(Strict(Value::Null)) }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> std::result::Result<Strict, A::Error> {
                let mut values = Vec::new();
                while let Some(Strict(value)) = seq.next_element()? { values.push(value); }
                Ok(Strict(Value::Array(values)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Strict, A::Error> {
                let mut values = Map::new();
                while let Some((key, Strict(value))) = map.next_entry::<String, Strict>()? {
                    if values.insert(key.clone(), value).is_some() { return Err(de::Error::custom(format!("duplicate key {key:?}"))); }
                }
                Ok(Strict(Value::Object(values)))
            }
        }
        decoder.deserialize_any(Read)
    }
}

fn text<'a>(value: &'a Value, what: &str) -> Result<&'a str> { value.as_str().ok_or_else(|| format!("{what} must be text")) }
fn numbers(value: &Value, what: &str) -> Result<Vec<f64>> {
    value.as_array().ok_or_else(|| format!("{what} must be a numeric list"))?.iter()
        .map(|v| v.as_f64().filter(|v| v.is_finite()).ok_or_else(|| format!("{what} must be a finite numeric list"))).collect()
}
fn host(port: &str) -> bool { ["manual:", "device:", "api:"].iter().any(|prefix| port.starts_with(prefix)) }

/// A generated Range keeps NumPy/previous UI ordering of operations and its
/// exact final endpoint; linked legacy ranges retain their own operation order.
pub fn range_values(start: f64, stop: f64, count: usize) -> Result<Vec<f64>> {
    if count == 0 || count > MAX_RANGE_POINTS { return Err(format!("Range points must be between 1 and {MAX_RANGE_POINTS}")); }
    if !start.is_finite() || !stop.is_finite() { return Err("Range endpoints must be finite".into()); }
    if count == 1 { return Ok(vec![start]); }
    let step = (stop - start) / (count - 1) as f64;
    let values: Vec<_> = (0..count).map(|i| if i == count - 1 { stop } else { i as f64 * step + start }).collect();
    if values.iter().any(|v| !v.is_finite()) { return Err("Range must produce finite numbers".into()); }
    Ok(values)
}

fn range(row: &Value) -> Result<Option<(f64, f64, usize)>> {
    let Some(range) = row.get("range") else { return Ok(None); };
    let fields = range.as_object().ok_or("Range must contain start, stop and count")?;
    if fields.len() != 3 || !["start", "stop", "count"].iter().all(|key| fields.contains_key(*key)) {
        return Err("Range must contain only start, stop and count".into());
    }
    let start = range["start"].as_f64().filter(|v| v.is_finite()).ok_or("Range start must be finite")?;
    let stop = range["stop"].as_f64().filter(|v| v.is_finite()).ok_or("Range stop must be finite")?;
    let count = range["count"].as_u64().and_then(|v| usize::try_from(v).ok()).filter(|v| (1..=MAX_RANGE_POINTS).contains(v))
        .ok_or_else(|| format!("Range points must be between 1 and {MAX_RANGE_POINTS}"))?;
    Ok(Some((start, stop, count)))
}

/// A linked parameter: it is not scanned, it follows its axis by a formula of `x` (a
/// coordinate of that axis, one value per point). Its `formula` and unit are all it holds.
fn normalize_link(entry: &Value) -> Result<Value> {
    let fields = entry.as_object().ok_or("a linked parameter is its port, its formula of x and an optional unit")?;
    if !fields.contains_key("port") || fields.keys().any(|key| !["port", "unit", "mode", "formula", "values", "value_text", "range"].contains(&key.as_str())) {
        return Err("a linked parameter is its port, its formula of x and an optional unit".into());
    }
    if let Some(mode) = entry.get("mode") {
        if text(mode, "linked mode")? != "formula" { return Err("a linked parameter follows its axis by a formula of x; Range and Values links are not offered".into()); }
    }
    let port = text(&entry["port"], "scan port")?;
    let unit = entry.get("unit").map(|v| text(v, "scan unit")).transpose()?.unwrap_or("");
    let formula = entry.get("formula").map(|v| text(v, "formula")).transpose()?.unwrap_or("x");
    Ok(json!({"port":port,"unit":unit,"mode":"formula","formula":formula,"values":[],"value_text":""}))
}

fn normalize_row(entry: &Value, linked: bool, index: usize) -> Result<Value> {
    if linked { return normalize_link(entry); }
    let fields = entry.as_object().ok_or("scan axis fields must be port, values, and optional unit, mode, value_text")?;
    let allowed: HashSet<&str> = ["port", "values", "range", "unit", "mode", "value_text", "formula", "links", "link_enabled", "coordinate_of"].into_iter().collect();
    if !fields.contains_key("port") || (!fields.contains_key("values") && !fields.contains_key("range")) || fields.keys().any(|key| !allowed.contains(key.as_str())) {
        return Err("scan axis fields must be port, values or range, and optional unit, mode, value_text, links".into());
    }
    let port = text(&entry["port"], "scan port")?;
    let unit = entry.get("unit").map(|v| text(v, "scan unit")).transpose()?.unwrap_or("");
    let mode = entry.get("mode").map(|v| text(v, "scan mode")).transpose()?.unwrap_or("range");
    if !["range", "values"].contains(&mode) { return Err(format!("scan axis {index} ({port:?}): mode must be range or values")); }
    let values = entry.get("values").map(|v| numbers(v, "Range values")).transpose()?.unwrap_or_default();
    let value_text = entry.get("value_text").map(|v| text(v, "value_text")).transpose()?.unwrap_or("");
    let mut row = json!({"port":port,"values":values,"unit":unit,"mode":mode,"value_text":value_text});
    if let Some((start, stop, count)) = range(entry)? { row["range"] = json!({"start":start,"stop":stop,"count":count}); }
    if let Some(parent) = entry.get("coordinate_of") {
        if !parent.is_null() && !parent.is_string() { return Err("coordinate_of must be text or null".into()); }
        row["coordinate_of"] = parent.clone();
    }
    if fields.contains_key("links") || fields.contains_key("link_enabled") {
        let enabled = entry.get("link_enabled").map(|v| v.as_bool().ok_or("link_enabled must be boolean")).transpose()?.unwrap_or(false);
        let links = entry.get("links").map(|v| v.as_array().ok_or("linked parameters must be a list")).transpose()?;
        row["link_enabled"] = json!(enabled);
        row["links"] = Value::Array(links.into_iter().flatten().map(|link| normalize_row(link, true, index)).collect::<Result<_>>()?);
    }
    Ok(row)
}

fn normalize(document: &Value) -> Result<Vec<Value>> {
    let parsed;
    let document = if let Some(source) = document.as_str() {
        if source.trim().is_empty() { return Err("the scan plan is empty; add an axis".into()); }
        parsed = serde_json::from_str::<Strict>(source).map_err(|e| format!("the scan plan: {e}"))?.0;
        &parsed
    } else { document };
    if document.as_object().is_none_or(|fields| fields.len() != 1 || !fields.contains_key("axes")) {
        return Err("a scan plan document carries only its axes".into());
    }
    let entries = document["axes"].as_array().ok_or("scan plan axes must be a list")?;
    let mut rows: Vec<Value> = entries.iter().enumerate().map(|(i, row)| normalize_row(row, false, i+1)).collect::<Result<_>>()?;
    rows.sort_by_key(|row| !(host(row["port"].as_str().unwrap()) || (row["link_enabled"] == true && row["links"].as_array().is_some_and(|links|
        links.iter().any(|link| host(link["port"].as_str().unwrap()))))));
    Ok(rows)
}

fn float_text(source: &str) -> Result<f64> {
    let source = source.trim();
    let bytes = source.as_bytes();
    for (i, &byte) in bytes.iter().enumerate() {
        if byte == b'_' && (i == 0 || i+1 == bytes.len() || !bytes[i-1].is_ascii_digit() || !bytes[i+1].is_ascii_digit()) {
            return Err("not a number".into());
        }
    }
    source.replace('_', "").parse::<f64>().map_err(|_| "not a number".into())
}

pub fn parse_values(source: &str) -> Result<Vec<f64>> {
    if source.trim().is_empty() { return Err("Values is empty; enter comma-separated numbers".into()); }
    source.split(',').enumerate().map(|(i, item)| {
        let value = float_text(item).map_err(|_| format!("Values item {} is not a number: {item:?}", i+1))?;
        if !value.is_finite() { return Err(format!("Values item {} must be finite", i+1)); }
        Ok(value)
    }).collect()
}

#[derive(Clone, Debug)]
enum Expr { Number(f64), Variable, Unary(bool, Box<Expr>), Binary(u8, Box<Expr>, Box<Expr>) }
impl Expr {
    fn nodes(&self) -> usize { match self { Self::Number(_) => 1, Self::Variable => 2, Self::Unary(_, child) => 2+child.nodes(), Self::Binary(_, a,b) => 2+a.nodes()+b.nodes() } }
    fn evaluate(&self, x: f64) -> Result<f64> {
        Ok(match self {
            Self::Number(v) => *v, Self::Variable => x,
            Self::Unary(negative, child) => child.evaluate(x)? * if *negative { -1.0 } else { 1.0 },
            Self::Binary(op,a,b) => {
                let (a,b) = (a.evaluate(x)?,b.evaluate(x)?);
                match op {
                    b'+' => a+b, b'-' => a-b, b'*' => a*b,
                    b'/' => { if b == 0.0 { return Err("cannot evaluate formula: float division by zero".into()); } a/b },
                    b'^' => { if b.abs() > 64.0 { return Err("formula exponent exceeds 64".into()); }
                        if a == 0.0 && b < 0.0 { return Err("cannot evaluate formula: 0.0 cannot be raised to a negative power".into()); }
                        a.powf(b) },
                    _ => unreachable!(),
                }
            }
        })
    }
}

struct Parser<'a> { source: &'a [u8], at: usize, depth: usize }
impl Parser<'_> {
    fn skip(&mut self) { while self.at < self.source.len() && self.source[self.at].is_ascii_whitespace() { self.at += 1; } }
    fn take(&mut self, token: &[u8]) -> bool {
        self.skip();
        if self.source[self.at..].starts_with(token) { self.at += token.len(); true } else { false }
    }
    fn sum(&mut self) -> Result<Expr> {
        let mut value = self.product()?;
        loop { let op = if self.take(b"+") { b'+' } else if self.take(b"-") { b'-' } else { break };
            value = Expr::Binary(op, Box::new(value), Box::new(self.product()?)); }
        Ok(value)
    }
    fn product(&mut self) -> Result<Expr> {
        let mut value = self.factor()?;
        loop { self.skip(); if self.source[self.at..].starts_with(b"**") { break; }
            let op = if self.take(b"*") { b'*' } else if self.take(b"/") { b'/' } else { break };
            value = Expr::Binary(op, Box::new(value), Box::new(self.factor()?)); }
        Ok(value)
    }
    fn factor(&mut self) -> Result<Expr> {
        self.depth += 1;
        if self.depth > 128 { return Err("formula is too complex".into()); }
        let result = if self.take(b"+") { Expr::Unary(false, Box::new(self.factor()?)) }
            else if self.take(b"-") { Expr::Unary(true, Box::new(self.factor()?)) }
            else { let atom = self.atom()?;
                if self.take(b"**") { Expr::Binary(b'^', Box::new(atom), Box::new(self.factor()?)) } else { atom } };
        self.depth -= 1;
        Ok(result)
    }
    fn atom(&mut self) -> Result<Expr> {
        if self.take(b"(") { let value = self.sum()?; if !self.take(b")") { return Err("invalid formula".into()); } return Ok(value); }
        if self.take(b"x") { return Ok(Expr::Variable); }
        self.skip(); let start = self.at;
        if self.source.get(start) == Some(&b'0') {
            if let Some(radix) = self.source.get(start+1).and_then(|v| match v.to_ascii_lowercase() { b'x'=>Some(16u32),b'o'=>Some(8),b'b'=>Some(2),_=>None }) {
                self.at += 2; let digits = self.at;
                while self.at < self.source.len() && (self.source[self.at].is_ascii_hexdigit() || self.source[self.at] == b'_') { self.at += 1; }
                let source = &self.source[digits..self.at];
                if source.is_empty() || source.last() == Some(&b'_') || source.windows(2).any(|v|v==b"__") { return Err("invalid formula".into()); }
                let mut bits = Vec::new();
                for &digit in source.iter().filter(|v| **v != b'_') {
                    let value = (digit as char).to_digit(radix).ok_or("invalid formula")?;
                    for shift in (0..radix.trailing_zeros()).rev() { bits.push(value & (1 << shift) != 0); }
                }
                let first = bits.iter().position(|bit|*bit).unwrap_or(bits.len());
                let bits = &bits[first..];
                if bits.len()>1024 { return Err("cannot evaluate formula: integer too large to convert to float".into()); }
                let mut top = bits.iter().take(53).fold(0u64,|v,bit| v*2+u64::from(*bit));
                if bits.len()>53 && bits[53] && (bits[54..].iter().any(|bit|*bit) || top%2==1) { top += 1; }
                return Ok(Expr::Number(top as f64 * 2f64.powi(bits.len().saturating_sub(53) as i32)));
            }
        }
        while self.at < self.source.len() {
            let c = self.source[self.at];
            if c.is_ascii_digit() || c == b'.' || c == b'_' || c == b'e' || c == b'E'
                || ((c == b'+' || c == b'-') && self.at > start && matches!(self.source[self.at-1], b'e'|b'E')) { self.at += 1; } else { break; }
        }
        if start == self.at { return Err("formula accepts numbers, x, parentheses and + - * / **".into()); }
        let source = std::str::from_utf8(&self.source[start..self.at]).map_err(|_| "invalid formula")?;
        if !source.contains(['.','e','E']) && source.starts_with('0') && source.bytes().any(|v|matches!(v,b'1'..=b'9')) {
            return Err("invalid formula".into());
        }
        Ok(Expr::Number(float_text(source).map_err(|_| "invalid formula")?))
    }
}

pub fn formula_values(source: &str, values: &[f64]) -> Result<Vec<f64>> {
    if source.chars().count() > 2048 { return Err("formula is too long".into()); }
    let mut parser = Parser { source:source.as_bytes(), at:0, depth:0 };
    let expression = parser.sum()?; parser.skip();
    if parser.at != parser.source.len() { return Err("formula accepts numbers, x, parentheses and + - * / **".into()); }
    if expression.nodes()+1 > 128 { return Err("formula is too complex".into()); }
    values.iter().map(|&x| { let value = expression.evaluate(x)?;
        if !value.is_finite() { return Err("formula must produce finite numbers".into()); } Ok(value) }).collect()
}

fn bank(row: &Value) -> Result<Vec<f64>> {
    if row["mode"] == "values" { return parse_values(row["value_text"].as_str().unwrap()); }
    if let Some((start,stop,count)) = range(row)? { return range_values(start,stop,count); }
    numbers(&row["values"], "Range values")
}

fn axis(row: &Value, values: Vec<f64>, parent: Option<String>) -> Result<AxisSpec> {
    let port = row["port"].as_str().unwrap();
    if let Some(name) = port.strip_prefix("manual:") { if name.trim().is_empty() { return Err("a manual axis carries a name".into()); } }
    let identity = if let Some(name) = port.strip_prefix("pulse:param:").or_else(||port.strip_prefix("api:")) { name.to_owned() }
        else if let Some(name) = port.strip_prefix("manual:") { name.trim().to_owned() }
        else if let Some(name) = port.strip_prefix("device:") { name.replacen(':', ".", 1) } else { port.to_owned() };
    Ok(AxisSpec { port:port.into(), identity:identity.clone(), label:identity, unit:row["unit"].as_str().unwrap().trim().into(),
        values, coordinate_of:parent, host_advanced:host(port) })
}

/// A port's value domain as its owner states it (`{port, unit, lo, hi, grid: {step, ties} | null}`;
/// ties "away" unless "even"), in the port's own unit.
struct Port { unit: String, domain: Domain }

fn ports(args: &Value) -> Result<HashMap<String, Port>> {
    let Some(entries) = args.get("ports").filter(|entries| !entries.is_null()) else { return Ok(HashMap::new()) };
    entries.as_array().ok_or("scan ports must be a list")?.iter().map(|entry| {
        let name = text(&entry["port"], "scan port")?;
        let bound = |key: &str| entry[key].as_f64().filter(|v| v.is_finite()).ok_or_else(|| format!("port {name:?} {key} must be finite"));
        let (lo, hi) = (bound("lo")?, bound("hi")?);
        if lo > hi { return Err(format!("port {name:?} has no usable range")); }
        let grid = match entry.get("grid").filter(|grid| !grid.is_null()) {
            None => None,
            Some(grid) => Some(Grid {
                step: grid["step"].as_f64().filter(|v| v.is_finite() && *v > 0.0).ok_or_else(|| format!("port {name:?} grid step must be positive"))?,
                ties: grid.get("ties").map_or(Ok(Ties::Away), |ties| text(ties, "grid ties").and_then(|ties|
                    Ties::parse(ties).ok_or_else(|| format!("port {name:?} grid ties must be away or even"))))?,
            }),
        };
        Ok((name.to_owned(), Port { unit: text(&entry["unit"], "port unit")?.to_owned(), domain: Domain { lo, hi, grid } }))
    }).collect()
}

/// A number as the decimal it is written as: its f64::DIGITS significant digits, all a float
/// holds faithfully, so the binary noise of a Range's or a formula's arithmetic, or of a unit's
/// conversion, is not read as a value of its own.
fn written(value: f64) -> String { format!("{value:.*e}", f64::DIGITS as usize - 1) }

/// The number a value's written decimal is: what an axis plays where its port leaves the value
/// as it is (0.30000000000000004 plays 0.3).
fn decimal(value: f64) -> f64 { written(value).parse().expect("a written decimal is a float") }

/// Where a point stands, as points are told apart: the number its written decimal is.
fn point_key(value: f64) -> u64 { number_key(decimal(value)) }

/// How an axis's values reach its port's grid, read once for the axis: the port's domain as
/// exact decimals, and the axis's unit and the port's as the registry reads them (None: one unit).
struct Reading { places: Places, units: Option<(Arc<Unit>, Arc<Unit>)> }

/// None where every value plays as the decimal written: a port without a grid, or a unit the
/// registry cannot read (the binding refuses that by name).
fn reading(port: &Port, unit: &str) -> Option<Reading> {
    port.domain.grid?;
    let unit = if unit.is_empty() { port.unit.as_str() } else { unit };
    let units = if unit == port.unit { None } else { Some((DEFAULT_UNITS.resolve(unit).ok()?, DEFAULT_UNITS.resolve(&port.unit).ok()?)) };
    Some(Reading { places: port.domain.places(), units })
}

impl Reading {
    /// A written decimal in the port's unit (`back`: from it), a prefix moving its decimal point
    /// (UnitRegistry::convert_decimal).
    fn convert(&self, text: &str, back: bool) -> Option<String> {
        let Some((axis, port)) = &self.units else { return Some(text.to_owned()) };
        let (source, target) = if back { (port, axis) } else { (axis, port) };
        let converted = DEFAULT_UNITS.convert_decimal(&Decimal::parse(text)?, source, target).ok()?.to_f64();
        converted.is_finite().then(|| written(converted))
    }

    /// `value` as the port plays it, in the axis's unit, and whether the port moved it: the
    /// grid point of the decimal written, or that decimal where it is on the grid already. A
    /// value outside the port's bounds stays the decimal written: the binding refuses it.
    fn on_port(&self, value: f64) -> (f64, bool) {
        let Some(native) = self.convert(&written(value), false).and_then(|text| Exact::parse(&text)) else { return (decimal(value), false) };
        if !self.places.holds(&native) { return (decimal(value), false); }
        let placed = self.places.place(&native);
        if placed == native { return (decimal(value), false); }
        let text = format!("{}{}e{}", if placed.negative { "-" } else { "" }, placed.mantissa.to_decimal(), placed.exponent);
        match self.convert(&text, true).and_then(|text| text.parse::<f64>().ok()) { Some(back) => (back, true), None => (decimal(value), false) }
    }
}

/// One axis as it plays: the values it plays (`spec.values`) -- each the decimal written, on its
/// port's domain where it has one -- and for each of them where it stands (`point_key`), where it
/// stood as written and whether the domain moved it; `points` were written, `moves` of them moved.
struct Played { spec: AxisSpec, keys: Vec<u64>, written: Vec<u64>, moved: Vec<bool>, points: usize, moves: usize }

fn played(row: &Value, written: Vec<f64>, parent: Option<String>, ports: &HashMap<String, Port>) -> Result<Played> {
    let reading = ports.get(row["port"].as_str().unwrap()).and_then(|port| reading(port, row["unit"].as_str().unwrap().trim()));
    let (values, moved): (Vec<f64>, Vec<bool>) = match &reading {
        Some(reading) => written.iter().map(|value| reading.on_port(*value)).unzip(),
        None => (written.iter().map(|value| decimal(*value)).collect(), vec![false; written.len()]),
    };
    let moves = moved.iter().filter(|moved| **moved).count();
    // Each value played is its decimal already.
    let keys = values.iter().map(|value| number_key(*value)).collect();
    Ok(Played { spec: axis(row, values, parent)?, keys, written: written.iter().map(|value| point_key(*value)).collect(), moved,
                points: written.len(), moves })
}

/// A row as it plays: its axis, then each linked parameter -- its formula of what the axis
/// plays -- or why one cannot be played.
struct RowPlay { axis: Result<Played>, links: Vec<Result<Played>> }

fn play(row: &Value, ports: &HashMap<String, Port>) -> RowPlay {
    let axis = bank(row).and_then(|values| played(row, values, row["coordinate_of"].as_str().map(str::to_owned), ports));
    let links = match &axis {
        Ok(master) if row["link_enabled"] == true => row["links"].as_array().into_iter().flatten().map(|linked| {
            let values = formula_values(linked["formula"].as_str().unwrap(), &master.spec.values)?;
            if linked["port"].as_str().unwrap().starts_with("manual:") { return Err("a linked parameter must be a scan slot, API or device parameter".into()); }
            played(linked, values, Some(row["port"].as_str().unwrap().into()), ports)
        }).collect(),
        _ => Vec::new(),
    };
    RowPlay { axis, links }
}

/// The plan's axes by group -- an axis with its linked parameters and coordinate_of rows --
/// where a group's members are of one length (unequal lengths are Plan::new's to refuse).
fn groups(plays: &mut [RowPlay]) -> Vec<Vec<&mut Played>> {
    let mut groups: Vec<(String, Vec<&mut Played>)> = Vec::new();
    for axis in plays.iter_mut().flat_map(|row| row.axis.iter_mut().chain(row.links.iter_mut().flatten())) {
        let key = axis.spec.coordinate_of.clone().unwrap_or_else(|| axis.spec.port.clone());
        match groups.iter_mut().find(|(group, _)| *group == key) { Some((_, members)) => members.push(axis), None => groups.push((key, vec![axis])) }
    }
    groups.into_iter().map(|(_, members)| members)
        .filter(|members| members.iter().all(|axis| axis.spec.values.len() == members[0].spec.values.len())).collect()
}

/// Points a port's grid made one are played once. A point the grid moved (in any member of
/// its group) is dropped where a point of the group the grid did not move plays what it plays,
/// or where an earlier kept point written otherwise does. A point not moved always plays: a
/// value written twice plays twice, and a return to a value is kept.
fn merge(plays: &mut [RowPlay]) {
    for mut members in groups(plays) {
        let length = members[0].spec.values.len();
        let played = |members: &[&mut Played], at: usize| -> Vec<u64> { members.iter().map(|axis| axis.keys[at]).collect() };
        let written = |members: &[&mut Played], at: usize| -> Vec<u64> { members.iter().map(|axis| axis.written[at]).collect() };
        let moved = |members: &[&mut Played], at: usize| members.iter().any(|axis| axis.moved[at]);
        let unmoved: HashSet<Vec<u64>> = (0..length).filter(|at| !moved(&members, *at)).map(|at| played(&members, at)).collect();
        let mut first: HashMap<Vec<u64>, Vec<u64>> = HashMap::new();
        let keep: Vec<bool> = (0..length).map(|at| !moved(&members, at) || (!unmoved.contains(&played(&members, at))
            && *first.entry(played(&members, at)).or_insert_with(|| written(&members, at)) == written(&members, at))).collect();
        for axis in &mut members {
            axis.spec.values = (0..length).filter(|at| keep[*at]).map(|at| axis.spec.values[at]).collect();
            axis.keys = (0..length).filter(|at| keep[*at]).map(|at| axis.keys[at]).collect();
            axis.written = (0..length).filter(|at| keep[*at]).map(|at| axis.written[at]).collect();
            axis.moved = (0..length).filter(|at| keep[*at]).map(|at| axis.moved[at]).collect();
        }
    }
}

/// A coordinate a grid made repeat under different points of one linked group: the dataset
/// could not tell those points apart (a repeat as authored is Plan::new's to refuse).
fn repeated(plays: &mut [RowPlay]) -> Option<String> {
    for members in groups(plays).into_iter().filter(|members| members.len() > 1) {
        let tuple = |at: usize| -> Vec<u64> { members.iter().map(|axis| axis.keys[at]).collect() };
        for axis in &members {
            let mut seen: HashMap<u64, usize> = HashMap::new();
            for at in 0..axis.spec.values.len() {
                let earlier = *seen.entry(axis.keys[at]).or_insert(at);
                if tuple(earlier) != tuple(at) && (axis.moved[earlier] || axis.moved[at]) {
                    let unit = if axis.spec.unit.is_empty() { String::new() } else { format!(" {}", axis.spec.unit) };
                    let shown = |key: u64| format!("{}{unit}", f64::from_bits(key));
                    return Some(format!("{:?} plays {} at two points of its linked group, written {} and {}: its knob's grid made \
                        them one, and alternative coordinates must be unique", axis.spec.port, shown(axis.keys[at]),
                        shown(axis.written[earlier]), shown(axis.written[at])));
                }
            }
        }
    }
    None
}

fn compile(rows: &[Value], mut plays: Vec<RowPlay>) -> Result<Plan> {
    if let Some(problem) = repeated(&mut plays) { return Err(problem); }
    let mut axes = Vec::new();
    for (index, (row, play)) in rows.iter().zip(plays).enumerate() {
        let failed = |error: String| format!("scan axis {} ({:?}): {error}", index+1, row["port"].as_str().unwrap());
        axes.push(play.axis.map_err(failed)?.spec);
        for linked in play.links { axes.push(linked.map_err(failed)?.spec); }
    }
    Plan::new(PlanSpec { axes, scan_repeats:1, run_repeats:1 })
}

fn facts(row: &Value, play: &RowPlay) -> Value {
    let explicit = row["values"].as_array().unwrap();
    let generated = range(row).unwrap();
    let (start,stop,count) = generated.unwrap_or_else(|| (explicit.first().and_then(Value::as_f64).unwrap_or(0.0),
        explicit.last().and_then(Value::as_f64).unwrap_or(0.0), explicit.len().max(1)));
    let magnitude = start.abs().max(stop.abs());
    let ulp = if magnitude == 0.0 { f64::from_bits(1) } else {
        let next = f64::from_bits(magnitude.to_bits()+1); next-magnitude
    };
    let uniform = generated.is_some() || explicit.len()<2 || range_values(start,stop,count).is_ok_and(|grid|
        grid.iter().zip(explicit).all(|(a,b)| (a-b.as_f64().unwrap()).abs() <= 4.0*ulp));
    let active = bank(row);
    let bounds = active.as_ref().ok().filter(|values| !values.is_empty()).map(|values|
        [values.iter().copied().fold(f64::INFINITY,f64::min),values.iter().copied().fold(f64::NEG_INFINITY,f64::max)]);
    let values_bounds=parse_values(row["value_text"].as_str().unwrap()).ok().map(|values|
        [values.iter().copied().fold(f64::INFINITY,f64::min),values.iter().copied().fold(f64::NEG_INFINITY,f64::max)]);
    // What plays, as its ends and count: the axis on its port's domain, and each linked
    // parameter's formula of it -- or why that formula cannot be evaluated (an editor's preview
    // line) -- with how many points were written, how many of them the port moved and how many
    // distinct values play.
    let ends = |axis: &Played| { let values = &axis.spec.values;
        json!({"first":values.first(),"last":values.last(),"count":values.len(),"written":axis.points,"moved":axis.moves,
            "distinct":axis.keys.iter().collect::<HashSet<_>>().len()}) };
    let played = play.axis.as_ref().ok().filter(|axis| !axis.spec.values.is_empty());
    let links: Vec<Value> = play.links.iter().zip(row["links"].as_array().into_iter().flatten()).map(|(linked, link)| match linked {
        Ok(axis) => { let mut fact = ends(axis); fact["port"] = link["port"].clone(); fact["problem"] = json!(""); fact },
        Err(error) => json!({"port":link["port"],"first":null,"last":null,"count":0,"problem":error}),
    }).collect();
    json!({"port":row["port"],"range_start":start,"range_stop":stop,"range_count":count,"range_uniform":uniform,
        "mode":row["mode"],"value_text":row["value_text"],"active_bounds":bounds,"values_bounds":values_bounds,
        "played":played.map(ends),"links":links,"problem":play.axis.as_ref().err().cloned().unwrap_or_default()})
}

/// Ordering/binding may inspect a filtered view whose linked parent is outside
/// that view. Full parent/cycle/coordinate admission remains Plan::new's job.
fn view_axes(args: &Value) -> Result<Vec<Value>> {
    let axes=args["axes"].as_array().ok_or("plan axes must be a list")?;
    if axes.is_empty() { return Err("a scan plan needs at least one axis".into()); }
    let mut names=HashSet::new();
    axes.iter().enumerate().map(|(index,axis)| {
        let axis=normalize_row(axis,false,index+1)?;
        let port=axis["port"].as_str().unwrap();
        if !names.insert(port.to_owned()) { return Err("a port may appear on one axis only".into()); }
        let values=numbers(&axis["values"],"axis values")?;
        if values.is_empty() { return Err(format!("axis {port:?} has no values to play")); }
        Ok(axis)
    }).collect()
}

fn order_view(args: &Value) -> Result<Value> {
    let axes=view_axes(args)?;
    let group=|index:usize| axes[index]["coordinate_of"].as_str().filter(|s|!s.is_empty()).unwrap_or(axes[index]["port"].as_str().unwrap());
    let host_groups:HashSet<_>=(0..axes.len()).filter(|index|host(axes[*index]["port"].as_str().unwrap())).map(group).collect();
    let mut order:Vec<_>=(0..axes.len()).collect();
    order.sort_by_key(|index|!host_groups.contains(group(*index)));
    Ok(json!({"order":order}))
}

fn bind_view(args: &Value) -> Result<Value> {
    let axes=view_axes(args)?;
    let ports=args["ports"].as_array().ok_or("scan ports must be a list")?;
    let ports:BTreeMap<_,_>=ports.iter().map(|port|Ok((text(&port["port"],"scan port")?,port))).collect::<Result<_>>()?;
    let mut bound=Vec::new();
    for axis in &axes {
        let name=axis["port"].as_str().unwrap();
        let Some(port)=ports.get(name) else {
            if let Some(reason)=args["withheld"].get(name).and_then(Value::as_str) {
                return Err(format!("{reason}; remove axis {name:?} or put a period inside the bracket"));
            }
            let offered=if ports.is_empty(){"nothing".into()}else{ports.keys().copied().collect::<Vec<_>>().join(", ")};
            return Err(format!("this pulse offers no scan port named {name:?}; it offers {offered}"));
        };
        let target=text(&port["unit"],"port unit")?;
        let source=axis["unit"].as_str().unwrap().trim();
        let source=if source.is_empty(){target}else{source};
        let low=port["lo"].as_f64().ok_or("port low bound must be numeric")?;
        let high=port["hi"].as_f64().ok_or("port high bound must be numeric")?;
        for value in numbers(&axis["values"],"axis values")? {
            let effective=if source==target {value}else{DEFAULT_UNITS.convert(value,source,target).map_err(|error|error.to_string())?};
            if !effective.is_finite(){return Err(format!("axis {name:?} converts to a non-finite port value"));}
            if effective<low || effective>high {
                return Err(format!("axis {name:?} plays {value:?} {source}, outside the port's range [{}, {}] {target}",
                    zlc_core::pyfmt::format_g(low,6),zlc_core::pyfmt::format_g(high,6)));
            }
        }
        bound.push(name);
    }
    Ok(json!({"ports":bound}))
}

/// The rows of a plan as written, read leniently: each axis's port, mode, unit, value text,
/// numeric values and links, with no rule applied (what an editor shows of a plan that
/// does not compile). None: not a readable plan document at all.
fn authored_rows(document: &Value) -> Option<Vec<Value>> {
    let parsed;
    let document = if let Some(source) = document.as_str() { parsed = serde_json::from_str::<Value>(source).ok()?; &parsed } else { document };
    fn authored_row(entry: &Value) -> Option<Value> {
        let text = |key: &str| entry.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
        let mut row = json!({"port": entry.get("port")?.as_str()?, "unit": text("unit"), "value_text": text("value_text"),
            "mode": entry.get("mode").and_then(Value::as_str).unwrap_or("range"),
            "values": entry.get("values").and_then(Value::as_array).map(|values| values.iter().filter_map(Value::as_f64).collect::<Vec<_>>()).unwrap_or_default()});
        for key in ["range", "coordinate_of", "formula", "link_enabled"] { if let Some(value) = entry.get(key) { row[key] = value.clone(); } }
        if let Some(links) = entry.get("links").and_then(Value::as_array) { row["links"] = Value::Array(links.iter().filter_map(authored_row).collect()); }
        Some(row)
    }
    Some(document.get("axes")?.as_array()?.iter().filter_map(authored_row).collect())
}

/// A region's walls on one axis, from the unit the region was drawn in (`source`: the drawn
/// dataset's axis unit) into the row's, low first.
fn bounds_in_row_unit(axis: &str, row: &Value, bounds: (f64, f64), source: &str) -> Result<(f64, f64)> {
    let row_unit = row["unit"].as_str().unwrap();
    let unit = if row_unit.is_empty() { source } else { row_unit };
    if source == unit { return Ok(bounds); }
    let spelled = |unit: &str| if unit.is_empty() { "1".to_owned() } else { unit.to_owned() };
    let (source_spelled, unit_spelled) = (spelled(source), spelled(unit));
    // A device's knob converts through the device: an amplitude in Vpp is a power only into the
    // channel's own load and waveform. Read here at the registry's 50-ohm sine, a region drawn in
    // mVpp over a row since switched to dBm filled another load's power. A prefix move, or a power
    // read in mW or dBm, is the same number into any load; a move through an amplitude is refused
    // by name.
    let family = |unit: &str| DEFAULT_UNITS.resolve(unit).and_then(|unit| DEFAULT_UNITS.family_of(&unit)).map_err(|error| error.to_string());
    let families = (family(&source_spelled)?, family(&unit_spelled)?);
    let through_load = |family: &Unit| matches!(family.conversion, zlc_core::units::Conversion::VoltageIntoLoad { .. });
    if row["port"].as_str().unwrap().starts_with("device:") && families.0 != families.1 && (through_load(&families.0) || through_load(&families.1)) {
        return Err(format!("selected scan axis '{axis}' row is in {unit}, region drawn in {source}: that conversion is the device's; \
            set the row to {source} to draw it"));
    }
    let convert = |value: f64| DEFAULT_UNITS.convert(value, &source_spelled, &unit_spelled).map_err(|error| error.to_string());
    let converted = [convert(bounds.0)?, convert(bounds.1)?];
    // A wall the row's unit has no value for -- below 0 mW or 0 Vpp, for a row now in dBm -- is
    // refused by name. Written as NaN it made the draft no plan at all, and the editor reading it
    // back retired every row the operator had authored.
    for (name, bound, value) in [("low", bounds.0, converted[0]), ("high", bounds.1, converted[1])] {
        if !value.is_finite() {
            return Err(format!("selected scan axis '{axis}' {name} {} {source} has no value in {unit}: draw the region where it has one",
                zlc_core::pyfmt::format_g(bound, 6)));
        }
    }
    Ok((converted[0].min(converted[1]), converted[0].max(converted[1])))
}

/// `scan.select`: the plan a region was drawn over, narrowed to it -- the one reading of a box
/// or an x range drawn on a scan's own plot, for every program that scans (the Seamless Scan's
/// `selection_patch`, the Atom Workbench's scan page).
///
/// `document`: the plan as the region was drawn over it. `axes`: the scanned axes of the dataset
/// the region was drawn on, each `{id, port, values, unit}` -- its id in the dataset, the port
/// it swept, the values it played and the unit the region is drawn in (null: none recorded).
/// `ranges`: the region's `{axis, lower, upper}` (its selection document's ranges).
///
/// A box or an x range on a scan's own plot names SCANNED axes -- that is what the dataset's
/// axes are -- so it says "sweep this part next". The region lands on the plan's row for the
/// port that axis swept. An axis the region does not name is untouched, and so is one it spans
/// whole -- a box the full height of an image narrows its columns only -- or one of a single
/// point. A region that names no scanned axis -- a camera ROI drawn on the frames a scan
/// captured -- sets nothing: the frames belong to the camera. Nor does a facet cell or a Scope
/// pin the axis it shows one coordinate of: that is where the operator looked, not what was
/// drawn.
///
/// A Range row keeps its point COUNT and its direction, because that is what the plan's form
/// offers (from, to, points): the same effort spent over the drawn range, walked the way it
/// was authored. Each end is read by itself. A wall within half a step of the scan's outermost
/// point -- the half pixel an image draws beyond its last column, a curve's margin -- is that
/// point's own cell: the row keeps the end it has. A wall past that, inside the data or beyond
/// it, is the new end as drawn, so a region reaching past what was scanned sweeps there next;
/// the plan's own check against the knob's limits says so when that is too far. A Values row
/// is an exact statement and stays one: the listed values the region holds, in their order and
/// spelling. A region holding none of an axis's listed values is refused by name.
///
/// The answer: whether the region names an axis of the plan (`named`; false: it sets nothing),
/// whether it narrows any (`changed`; false: the plan as it was drawn over is the answer), and
/// the plan's rows as they now stand (`document`).
fn select(args: &Value) -> Result<Value> {
    let mut rows = normalize(&args["document"])?;
    let scanned = args["axes"].as_array().ok_or("the region was drawn on data that names no scanned axes")?;
    let (mut named, mut changed) = (false, false);
    for chosen in args["ranges"].as_array().into_iter().flatten() {
        let axis = chosen["axis"].as_str().unwrap_or("");
        let Some(recorded) = scanned.iter().find(|recorded| recorded["id"] == axis) else { continue };
        let port = text(&recorded["port"], "scanned axis port")?;
        // The plan's row for that port (a port stands on one row).
        let Some(row) = rows.iter_mut().rev().find(|row| row["port"] == port) else { continue };
        named = true;
        let listed = row["mode"] == "values";
        let items: Vec<String> = if listed { row["value_text"].as_str().unwrap().split(',').map(|item| item.trim().to_owned()).collect() } else { Vec::new() };
        let authored = bank(row)?;
        if authored.len() < 2 { continue; }
        let mut played = numbers(&recorded["values"], "scanned axis values")?;
        played.sort_by(f64::total_cmp);
        played.dedup();
        if played.len() < 2 { continue; }
        let (first, last) = (played[0], played[played.len() - 1]);
        let wall = |key: &str| chosen[key].as_f64().filter(|value| value.is_finite()).ok_or_else(|| format!("selected scan axis '{axis}': the region's {key} wall is not a number"));
        let (lower, upper) = (wall("lower")?, wall("upper")?);
        // The outermost points' own cells: half a step either side of each.
        let keeps_low = if listed { lower <= first } else { (lower - first).abs() <= (played[1] - first) / 2.0 };
        let keeps_high = if listed { upper >= last } else { (upper - last).abs() <= (last - played[played.len() - 2]) / 2.0 };
        if keeps_low && keeps_high { continue; }
        let source = recorded["unit"].as_str().ok_or_else(|| format!("selected scan axis '{axis}' has no recorded unit"))?;
        if !(lower < upper) { return Err(format!("selected scan axis '{axis}': the region has no width")); }
        let (mut low, mut high) = bounds_in_row_unit(axis, row, (lower, upper), source)?;
        if listed {
            let kept: Vec<&str> = items.iter().zip(&authored).filter(|(_, value)| low <= **value && **value <= high).map(|(item, _)| item.as_str()).collect();
            if kept.is_empty() { return Err(format!("selected scan axis '{axis}': the region holds none of its listed values")); }
            row["value_text"] = json!(kept.join(", "));
        } else {
            // An end the region leaves in its outermost cell stays as the row has it.
            let (a, b) = (authored[0], authored[authored.len() - 1]);
            if keeps_low { low = a.min(b); }
            if keeps_high { high = a.max(b); }
            if !(low < high) { return Err(format!("selected scan axis '{axis}': the region lies wholly past the end the row keeps")); }
            let (start, stop) = if a <= b { (low, high) } else { (high, low) };
            if row.get("range").is_some() {
                row["range"] = json!({"start": start, "stop": stop, "count": authored.len()});
                row["values"] = json!([]);
            } else {
                row["values"] = json!(range_values(start, stop, authored.len())?);
            }
        }
        changed = true;
    }
    Ok(json!({"named": named, "changed": changed, "document": {"axes": rows}}))
}

/// Global read-only native operation used by draft validation, editor preview
/// and execution admission. The offline helper dispatches this same function.
pub fn dispatch(operation: &str, args: &Value) -> Result<Value> {
    match operation {
        "scan.select" => return select(args),
        "scan.order" => return order_view(args),
        "scan.bind" => return bind_view(args),
        "scan.values" => return Ok(json!({"values":parse_values(text(&args["text"], "Values")?)?})),
        "scan.formula" => return Ok(json!({"values":formula_values(text(&args["source"], "formula")?, &numbers(&args["values"], "formula values")?)?})),
        "scan.range" => { let row = json!({"range":{"start":args["start"],"stop":args["stop"],"count":args["count"]}});
            let (start,stop,count) = range(&row)?.unwrap(); return Ok(json!({"values":range_values(start,stop,count)?})); },
        "scan.compile" => {},
        _ => return Err(format!("unknown scan authoring operation {operation}")),
    }
    let mode = args.get("mode").and_then(Value::as_str).unwrap_or("compile");
    if !["normalize","compile","preview"].contains(&mode) { return Err("scan compile mode must be normalize, compile or preview".into()); }
    let rows = match normalize(&args["document"]) {
        Ok(rows) => rows,
        // An editor's preview of a plan one of whose rows is wrong (a count past the limit, a
        // value it cannot read) still shows every row as written, the reason beside them:
        // rows that vanished would be authored again from what is left.
        Err(error) if mode == "preview" => match authored_rows(&args["document"]) {
            Some(rows) => return Ok(json!({"document":{"axes":rows},"rows":rows,"axis_facts":[],"problem":error})),
            None => return Err(error),
        },
        Err(error) => return Err(error),
    };
    let mut result = json!({"document":{"axes":rows},"rows":rows});
    if mode == "normalize" { return Ok(result); }
    let ports = ports(args)?;
    let mut plays: Vec<RowPlay> = rows.iter().map(|row| play(row, &ports)).collect();
    merge(&mut plays);
    result["axis_facts"] = Value::Array(rows.iter().zip(&plays).map(|(row, play)| facts(row, play)).collect());
    match compile(&rows, plays) {
        Ok(plan) => {
            result["axes"] = Value::Array(plan.axes().iter().map(|axis| { let mut value = json!({"port":axis.port,"values":axis.values,"unit":axis.unit});
                if let Some(parent) = &axis.coordinate_of { value["coordinate_of"] = json!(parent); } value }).collect());
            result["shape"] = json!(plan.axes().iter().filter(|axis| axis.coordinate_of.is_none()).map(|axis|axis.values.len()).collect::<Vec<_>>());
            result["point_count"] = json!(plan.point_count()); result["outer_count"] = json!(plan.outer_count()); result["inner_count"] = json!(plan.inner_count());
            result["problem"] = json!("");
        },
        Err(error) if mode == "preview" => result["problem"] = json!(error),
        Err(error) => return Err(error),
    }
    Ok(result)
}
