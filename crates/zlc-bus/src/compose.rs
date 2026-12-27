//! What `zlc-mcp` makes of several calls: `wait_for` and `batch`. The program is
//! asked one call at a time and checks each as a client's own; between two of them
//! a client that waits no longer is noticed, and no more are made.

use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::catalog::{self, Answered, Batch, PathStep, WaitFor};

/// What a call answered: its reply, and its pictures as the program gave them.
#[derive(Clone, Debug, Default)]
pub struct Answer { pub reply: Value, pub pictures: Vec<Value> }

impl From<Value> for Answer { fn from(reply: Value) -> Self { Self { reply, pictures: Vec::new() } } }

/// The program the calls are for, asked one of them.
pub type Ask<'a> = &'a dyn Fn(&str, Value) -> Result<Answer, String>;
/// Whether the client still waits for the answer.
pub type Wanted<'a> = &'a dyn Fn() -> bool;

const LEFT: &str = "The client waits for this no longer.";

fn field<'a>(value: &'a Value, path: &[PathStep]) -> Option<&'a Value> {
    path.iter().try_fold(value, |value, step| match step {
        PathStep::Key(key) => value.get(key.as_str()),
        PathStep::Index(index) => value.get(*index as usize),
    })
}

/// Whether two JSON values are the same. A number is its value, however a client writes it (5, 5.0).
pub fn same(one: &Value, other: &Value) -> bool {
    match (one, other) {
        (Value::Number(one), Value::Number(other)) if one.is_f64() || other.is_f64() => one.as_f64() == other.as_f64(),
        (Value::Array(one), Value::Array(other)) => one.len() == other.len() && one.iter().zip(other).all(|(one, other)| same(one, other)),
        (Value::Object(one), Value::Object(other)) => one.len() == other.len() && one.iter().all(|(key, value)| other.get(key).is_some_and(|other| same(value, other))),
        _ => one == other,
    }
}

pub fn wait_for(request: WaitFor, ask: Ask, wanted: Wanted) -> Result<Answer, String> {
    if !catalog::find(&request.tool).is_some_and(|spec| spec.read_only && spec.answered == Answered::Program && !spec.waits()) {
        return Err(format!("wait_for reads again and again a command that only reads, and at once; {} is not one: call it by itself", request.tool));
    }
    let arguments = Value::Object(request.arguments.unwrap_or_default());
    let deadline = Instant::now() + request.timeout_seconds.unwrap_or_default().0;
    // Each read is a whole projection on the instrument's turn: quick at first, then backing off.
    let mut delay = Duration::from_millis(20);
    loop {
        let result = ask(&request.tool, arguments.clone())?.reply;
        let value = field(&result, &request.path).ok_or_else(|| format!("{} has no field {} in its reply. A line of its lists leaves out what is none or no: \
            name the one that is meant, whose row says all", request.tool, path_json(&request.path)))?;
        let (met, now) = (same(value, &request.equals), Instant::now());
        if met || now >= deadline { return Ok(json!({"timed_out": !met, "result": result}).into()); }
        std::thread::sleep(delay.min(deadline - now));
        if !wanted() { return Err(LEFT.into()); }
        delay = (delay * 3 / 2).min(Duration::from_millis(250));
    }
}

fn path_json(path: &[PathStep]) -> Value {
    Value::Array(path.iter().map(|step| match step { PathStep::Key(key) => json!(key), PathStep::Index(index) => json!(index) }).collect())
}

/// Whether a call has done what it is for: what it waited for has come. (A refusal is an error; any other word of a
/// reply is the caller's to judge, by its `expect`.)
fn came(reply: &Value) -> bool { reply["timed_out"] != true && reply["reached"] != false }

/// `{"$result": [i, key, index, ...]}` is that field of an earlier completed call's reply.
fn bind(value: &Value, completed: &[Value]) -> Result<Value, String> {
    match value {
        Value::Object(object) if object.len() == 1 && object.contains_key("$result") => {
            let path = object["$result"].as_array().filter(|path| !path.is_empty())
                .ok_or("$result is [call index, then the keys and indices of its reply]")?;
            let index = path[0].as_u64().filter(|index| (*index as usize) < completed.len())
                .ok_or("$result must name an earlier completed call")?;
            path[1..].iter().try_fold(&completed[index as usize], |value, step| match step {
                Value::String(key) => value.get(key.as_str()),
                Value::Number(number) => number.as_u64().and_then(|index| value.get(index as usize)),
                _ => None,
            }).cloned().ok_or_else(|| format!("Call {index}'s reply has no field {}; read it, do not replay the writes", Value::Array(path[1..].to_vec())))
        }
        Value::Object(object) => object.iter().map(|(key, item)| Ok((key.clone(), bind(item, completed)?))).collect::<Result<_, String>>().map(Value::Object),
        Value::Array(items) => items.iter().map(|item| bind(item, completed)).collect::<Result<_, _>>().map(Value::Array),
        other => Ok(other.clone()),
    }
}

pub fn batch(request: Batch, ask: Ask, wanted: Wanted) -> Result<Answer, String> {
    if !(1..=16).contains(&request.calls.len()) { return Err("batch takes 1 to 16 calls".into()); }
    let specs = request.calls.iter().map(|call| match catalog::find(&call.tool) {
        None => Err(format!("unknown tool {:?}", call.tool)),
        Some(spec) if spec.answered != Answered::Program && spec.name != "wait_for" => Err(format!("{} is not for a batch: call it by itself", spec.name)),
        Some(spec) => Ok(spec),
    }).collect::<Result<Vec<_>, _>>()?;
    let (mut results, mut replies, mut pictures) = (Vec::new(), Vec::new(), Vec::new());
    for (index, (call, spec)) in request.calls.iter().zip(specs).enumerate() {
        if !wanted() { return Err(LEFT.into()); }
        let answer = bind(&Value::Object(call.arguments.clone().unwrap_or_default()), &replies).and_then(|arguments| match spec.name {
            "wait_for" => wait_for(spec.read(arguments)?, ask, wanted),
            tool => ask(tool, arguments),
        });
        let completed = match answer {
            Ok(answer) => {
                let completed = came(&answer.reply) && call.expect.iter().flatten().all(|(key, value)| answer.reply.get(key).is_some_and(|told| same(told, value)));
                results.push(json!({"tool": call.tool, "result": answer.reply, "completed": completed}));
                replies.push(answer.reply);
                pictures.extend(answer.pictures);
                completed
            }
            Err(error) => { results.push(json!({"tool": call.tool, "error": error, "completed": false})); false }
        };
        if !completed {
            return Ok(Answer { reply: json!({"completed": false, "stopped_at": index, "results": results,
                "note": "Earlier effects remain. Read this reply and the state; do not replay the whole batch."}), pictures });
        }
    }
    Ok(Answer { reply: json!({"completed": true, "results": results}), pictures })
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};

    use super::*;

    fn picture(panel: &Value) -> Value { json!({"mimeType": "image/png", "data": panel}) }

    /// A program with a run that has completed once it has been read three times, and a device that answers no.
    fn asked<'a>(reads: &'a Cell<u32>, calls: &'a RefCell<Vec<String>>) -> impl Fn(&str, Value) -> Result<Answer, String> + 'a {
        move |tool, arguments| {
            calls.borrow_mut().push(tool.to_owned());
            match tool {
                "get_state" => { reads.set(reads.get() + 1); Ok(json!({"logic": [{"state": if reads.get() >= 3 { "completed" } else { "running" }}]}).into()) }
                "start_node" => Ok(json!({"node": arguments["node"], "run": "scan#1"}).into()),
                "wait" if arguments["run"] == "scan#1" => Ok(json!({"timed_out": false, "reached": arguments["until"] != "ready", "run": {"run": "scan#1", "state": "completed"}}).into()),
                "device_query" => Ok(json!({"result": false}).into()),
                "get_panel_image" => Ok(Answer { reply: json!({"width": 2}), pictures: vec![picture(&arguments["panel"])] }),
                _ => Err(format!("{tool} is refused: {arguments}")),
            }
        }
    }

    fn told<T: serde::de::DeserializeOwned>(value: Value) -> T { serde_json::from_value(value).unwrap() }

    #[test]
    fn a_wait_reads_until_the_field_is_so_or_nobody_waits() {
        let (reads, calls) = (Cell::new(0), RefCell::new(Vec::new()));
        let ask = asked(&reads, &calls);
        let done = json!({"tool": "get_state", "path": ["logic", 0, "state"], "equals": "completed"});
        let answer = wait_for(told(done.clone()), &ask, &|| true).unwrap().reply;
        assert_eq!((answer["timed_out"].clone(), answer["result"]["logic"][0]["state"].clone(), reads.get()), (json!(false), json!("completed"), 3));
        reads.set(0);
        assert_eq!(wait_for(told(done), &ask, &|| false).unwrap_err(), LEFT);
        assert_eq!(reads.get(), 1, "it is not read again for nobody");
        let timed = wait_for(told(json!({"tool": "get_state", "path": ["logic", 0, "state"], "equals": "gone", "timeout_seconds": 0})), &ask, &|| true).unwrap().reply;
        assert_eq!((timed["timed_out"].clone(), timed["result"]["logic"][0]["state"].clone()), (json!(true), json!("running")));
        // A field that is not there is said at once, not waited for.
        assert!(wait_for(told(json!({"tool": "get_state", "path": ["gone"], "equals": 1})), &ask, &|| true).unwrap_err().contains("no field [\"gone\"]"));
        for tool in ["start_node", "wait", "pulse_wait_done", "wait_for", "batch", "guide", "nothing"] {
            assert!(wait_for(told(json!({"tool": tool, "path": [], "equals": 1})), &ask, &|| true).unwrap_err().contains("is not one"), "{tool}");
        }
    }

    #[test]
    fn a_batch_goes_on_while_each_call_is_done_and_somebody_waits() {
        let (reads, calls) = (Cell::new(0), RefCell::new(Vec::new()));
        let ask = asked(&reads, &calls);
        let answer = batch(told(json!({"calls": [{"tool": "start_node", "arguments": {"node": "scan"}}, {"tool": "wait", "arguments": {"node": "scan", "run": {"$result": [0, "run"]}}},
            {"tool": "get_panel_image", "arguments": {"panel": "p"}}, {"tool": "wait_for", "arguments": {"tool": "get_state", "path": ["logic", 0, "state"], "equals": "completed"}}]})), &ask, &|| true).unwrap();
        assert_eq!((answer.reply["completed"].clone(), answer.reply["results"].as_array().unwrap().len()), (json!(true), 4), "{}", answer.reply);
        assert_eq!(answer.pictures, [picture(&json!("p"))], "a picture asked for on the way is there");
        // It stops at what was refused, or is not as expected; what ran before is said.
        let stopped = batch(told(json!({"calls": [{"tool": "get_panel_image", "arguments": {"panel": "p"}}, {"tool": "stop_all"}, {"tool": "get_state"}]})), &ask, &|| true).unwrap().reply;
        assert_eq!((stopped["completed"].clone(), stopped["stopped_at"].clone(), stopped["results"].as_array().unwrap().len()), (json!(false), json!(1), 2), "{stopped}");
        assert!(stopped["results"][1]["error"].as_str().unwrap().contains("refused"));
        // A step that did not come to what it waited for ends it; what a device answers is a value, for `expect` to judge.
        let step = |call: Value| batch(told(json!({"calls": [call, {"tool": "get_state"}]})), &ask, &|| true).unwrap().reply["completed"] == true;
        assert!(step(json!({"tool": "device_query"})) && !step(json!({"tool": "device_query", "expect": {"result": true}})));
        assert!(step(json!({"tool": "get_panel_image", "expect": {"width": 2.0}})) && !step(json!({"tool": "get_panel_image", "expect": {"width": 3}})));
        assert!(!step(json!({"tool": "wait", "arguments": {"run": "scan#1", "until": "ready"}})));
        assert!(!step(json!({"tool": "wait_for", "arguments": {"tool": "get_state", "path": ["logic", 0, "state"], "equals": "gone", "timeout_seconds": 0}})));
        // Nobody waits any more after the first call: the second is not made.
        calls.borrow_mut().clear();
        let left = Cell::new(2);
        let wanted = || { left.set(left.get() - 1); left.get() > 0 };
        assert_eq!(batch(told(json!({"calls": [{"tool": "start_node"}, {"tool": "start_node"}]})), &ask, &wanted).unwrap_err(), LEFT);
        assert_eq!(*calls.borrow(), ["start_node"]);
        for calls in [json!([]), json!([{"tool": "batch"}]), json!([{"tool": "guide"}]), json!([{"tool": "nothing"}])] {
            assert!(batch(told(json!({"calls": calls})), &ask, &|| true).is_err());
        }
    }

    #[test]
    fn a_number_is_its_value_however_it_is_written() {
        assert!(same(&json!(5), &json!(5.0)) && same(&json!({"at": [1, 2.0]}), &json!({"at": [1.0, 2]})));
        assert!(!same(&json!(5), &json!("5")) && !same(&json!([1]), &json!([1, 2])) && !same(&json!({"a": 1}), &json!({"b": 1})));
        assert!(!same(&json!(9007199254740993_u64), &json!(9007199254740992_u64)), "whole numbers to the last digit");
    }

    #[test]
    fn a_result_reference_reads_an_earlier_reply() {
        let earlier = [json!({"run": {"run": "occupancy#1"}, "rows": [10, 20]})];
        assert_eq!(bind(&json!({"node": "x", "run": {"$result": [0, "run", "run"]}, "n": [{"$result": [0, "rows", 1]}]}), &earlier).unwrap(),
                   json!({"node": "x", "run": "occupancy#1", "n": [20]}));
        assert!(bind(&json!({"$result": [1, "run"]}), &earlier).is_err());
        assert!(bind(&json!({"$result": [0, "missing"]}), &earlier).unwrap_err().contains("do not replay"));
    }
}
