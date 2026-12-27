//! The operator guide (`guide`): how the instrument's workflows go, by topic, and
//! what each tool takes, for the clients that show their models less of `tools/list`.

use std::sync::LazyLock;

use serde_json::{Value, json};

use crate::catalog::{self, COMMANDS};

/// `## <topic>` sections.
const GUIDE: &str = include_str!("guide.md");

fn sections() -> impl Iterator<Item = (&'static str, &'static str)> {
    GUIDE.split("\n## ").skip(1).map(|section| {
        let (name, body) = section.split_once('\n').unwrap_or((section, ""));
        (name.trim(), body.trim())
    })
}

/// The topic that names every tool.
const TOOLS: &str = "tools";

fn tools() -> String {
    COMMANDS.iter().map(|spec| format!("{}{}: {}\n", spec.name, if spec.read_only { " (only reads)" } else { "" }, spec.summary)).collect()
}

/// What the guide says of `topic`: its section, and the tool of that name (`fit` is both).
pub fn guide(topic: &str) -> Result<Value, String> {
    let topics: Vec<&str> = sections().map(|(name, _)| name).chain([TOOLS]).collect();
    // A checkout may carry CRLF; the text is the same.
    let content = if topic == TOOLS { Some(tools()) } else { sections().find(|(name, _)| *name == topic).map(|(_, body)| body.replace('\r', "")) };
    let tool = catalog::find(topic);
    if content.is_none() && tool.is_none() { return Err(format!("No guide topic {topic:?}; topics: {}, or a tool's name", topics.join(", "))); }
    let mut said = json!({"topic": topic});
    if let Some(content) = content { said["content"] = json!(content); }
    if let Some(spec) = tool { said["tool"] = spec.tool(); }
    said["topics"] = json!(topics);
    Ok(said)
}

/// Names these tools and this guide: a program and the zlc-mcp of its release have the same, those of another release
/// need not (door.rs).
pub fn edition() -> &'static str {
    static EDITION: LazyLock<String> = LazyLock::new(|| {
        // FNV-1a, 64 bits.
        let said = COMMANDS.iter().map(|spec| spec.tool().to_string()).chain([GUIDE.replace('\r', "")]);
        format!("{:016x}", said.flat_map(String::into_bytes).fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)))
    });
    &EDITION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_topic_is_named_where_the_guide_is_asked_for() {
        let said = guide("devices").unwrap();
        let topics: Vec<&str> = said["topics"].as_array().unwrap().iter().map(|topic| topic.as_str().unwrap()).collect();
        let named = guide("guide").unwrap()["tool"]["inputSchema"]["properties"]["topic"]["description"].as_str().unwrap().to_owned();
        for topic in &topics { assert!(named.contains(topic), "guide topic {topic} is not named in the guide command"); }
        assert_eq!((topics[0], topics[topics.len() - 1]), ("overview", TOOLS));
        assert!(sections().all(|(_, body)| !body.is_empty()));
        assert!(said["content"].as_str().unwrap().starts_with("`add_device") && said.get("tool").is_none());
        assert!(guide("nothing").unwrap_err().contains("overview, setup"));
    }

    #[test]
    fn a_tool_says_what_it_takes() {
        assert_eq!(guide("start_node").unwrap()["tool"], catalog::find("start_node").unwrap().tool());
        let fit = guide("fit").unwrap();
        assert!(fit["content"].is_string() && fit["tool"]["name"] == "fit", "both a section and a tool");
        let all = guide(TOOLS).unwrap()["content"].as_str().unwrap().to_owned();
        assert!(COMMANDS.iter().all(|spec| all.lines().any(|line| line.starts_with(spec.name))));
        assert!(catalog::find("start_node").unwrap().read::<catalog::Empty>(json!({"node": 1})).unwrap_err().ends_with("(guide {topic: \"start_node\"} says what it takes)"));
    }
}
