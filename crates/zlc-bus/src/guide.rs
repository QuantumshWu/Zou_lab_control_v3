//! The operator guide (`guide`): how the instrument's workflows go, by topic.

use serde_json::{Value, json};

/// `## <topic>` sections.
const GUIDE: &str = include_str!("guide.md");

fn sections() -> impl Iterator<Item = (&'static str, &'static str)> {
    GUIDE.split("\n## ").skip(1).map(|section| {
        let (name, body) = section.split_once('\n').unwrap_or((section, ""));
        (name.trim(), body.trim())
    })
}

/// What the guide says of `topic`.
pub fn guide(topic: &str) -> Result<Value, String> {
    let topics: Vec<&str> = sections().map(|(name, _)| name).collect();
    let (_, content) = sections().find(|(name, _)| *name == topic).ok_or_else(|| format!("No guide topic {topic:?}; topics: {}", topics.join(", ")))?;
    // A checkout may carry CRLF; the text is the same.
    Ok(json!({"topic": topic, "content": content.replace('\r', ""), "topics": topics}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_topic_is_named_where_the_guide_is_asked_for() {
        let topics: Vec<&str> = sections().map(|(name, _)| name).collect();
        let named = crate::catalog::find("guide").unwrap().input_schema()["properties"]["topic"]["description"].as_str().unwrap().to_owned();
        for topic in &topics { assert!(named.contains(topic), "guide topic {topic} is not named in the guide command"); }
        assert_eq!(topics[0], "overview");
        assert!(sections().all(|(_, body)| !body.is_empty()));
        assert!(guide("devices").unwrap()["content"].as_str().unwrap().starts_with("`add_device"));
        assert!(guide("nothing").unwrap_err().contains("overview, setup"));
    }
}
