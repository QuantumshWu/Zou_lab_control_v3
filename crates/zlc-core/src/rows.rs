//! What a state's rows say, and what a window draws their forms from.
//!
//! A row -- a logic node's, a device's and each of its fields', a panel's, a board entry's -- says at its
//! own level what the thing is and does. What only its window needs, to draw the thing's form (its
//! settings as controls, what each offers, the words beside them), is under one key, [`FORM`]: most of a
//! state by size, and none of it says anything of the instrument. A window is told both; any other
//! reader is told what the rows say, and a row's form when it asks for that row.
use serde_json::Value;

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

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_rows_facts_are_all_it_says_but_its_forms() {
        let rows = json!([{"instance_id": "rf", "state": "open", "form": {"controls": [1]},
            "fields": [{"name": "power", "current": -3.0, "form": {"units": ["dBm"]}}], "parameters": {"form": "kept: a value of its own"}}]);
        assert_eq!(facts(&rows), json!([{"instance_id": "rf", "state": "open", "fields": [{"name": "power", "current": -3.0}],
            "parameters": {"form": "kept: a value of its own"}}]));
        assert_eq!(facts(&Value::Null), Value::Null, "a device whose fields were not read has none");
    }
}
