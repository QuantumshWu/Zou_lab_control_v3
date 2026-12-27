//! What a state's rows say, and what a window draws their forms from.
//!
//! A row -- a logic node's, a device's and each of its fields', a panel's, a board entry's -- says at its
//! own level what the thing is and does. What only its window needs, to draw the thing's form (its
//! settings as controls, what each offers, the words beside them), is under one key, [`FORM`]: most of a
//! state by size, and none of it says anything of the instrument. A window is told both; any other
//! reader is told what the rows say, a row's form when it asks for that row, and of a list a [`line`] each.
use serde_json::{Value, json};

/// The key a row's form is under.
pub const FORM: &str = "form";

/// `row` without its form, nor its fields' (a device's fields are rows of their own); of a list, each row so.
pub fn facts(row: &Value) -> Value {
    match row {
        Value::Array(rows) => Value::Array(rows.iter().map(facts).collect()),
        Value::Object(said) => Value::Object(said.iter().filter(|(key, _)| *key != FORM)
            .map(|(key, value)| (key.clone(), if key == "fields" { facts(value) } else { value.clone() })).collect()),
        _ => row.clone(),
    }
}

/// What of a row `says` names, each where the row has it; what says nothing (none, no, an empty list) is left out.
pub fn line(row: &Value, says: &[&str]) -> Value {
    let nothing = |value: &Value| match value {
        Value::Null => true, Value::Bool(yes) => !yes, Value::Number(_) => false,
        Value::String(text) => text.is_empty(), Value::Array(items) => items.is_empty(), Value::Object(items) => items.is_empty(),
    };
    let mut told = json!({});
    for at in says {
        let Some(said) = row.pointer(at).filter(|said| !nothing(said)) else { continue };
        *at.split('/').skip(1).fold(&mut told, |place, key| &mut place[key]) = said.clone();
    }
    told
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rows_facts_are_all_it_says_but_its_forms() {
        let rows = json!([{"instance_id": "rf", "state": "open", "form": {"controls": [1]},
            "fields": [{"name": "power", "current": -3.0, "form": {"units": ["dBm"]}}], "parameters": {"form": "kept: a value of its own"}}]);
        assert_eq!(facts(&rows), json!([{"instance_id": "rf", "state": "open", "fields": [{"name": "power", "current": -3.0}],
            "parameters": {"form": "kept: a value of its own"}}]));
        assert_eq!(facts(&Value::Null), Value::Null, "a device whose fields were not read has none");
    }

    #[test]
    fn a_line_leaves_out_what_says_nothing() {
        let row = json!({"id": "a", "ready": false, "size": 0, "error": {"type": "OSError", "message": "gone"}, "notes": [], "title": null});
        assert_eq!(line(&row, &["/id", "/ready", "/size", "/error/message", "/notes", "/title", "/other"]), json!({"id": "a", "size": 0, "error": {"message": "gone"}}));
    }
}
