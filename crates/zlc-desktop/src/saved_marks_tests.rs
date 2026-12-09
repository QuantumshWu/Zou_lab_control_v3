//! A saved panel's marked samples come back with its Figure: the save writes them, the Figure Viewer's mount
//! puts them on the reopened dataset's event, and the curve drawn from it reads them as the live one did.
use std::sync::Arc;

use serde_json::json;
use zlc_core::runtime::Runtime;
use zlc_plot::host::service::Service;
use zlc_plot::projection::Source;
use zlc_plot::projection::model::{MarkedRows, SAVED_SAMPLE_MARKS};

use crate::{archive::MountedArchive, science::Science};

#[test]
fn a_reopened_saved_panel_marks_the_samples_its_saved_image_marks() {
    let trace = json!({"signal": "populations", "storage": "latest", "repeat": [],
        "point": [{"id": "time", "name": "t", "role": "sample-time", "unit": "us", "values": [0.0, 1.0, 2.0]}],
        "cell": [{"id": "state", "name": "state", "role": "site", "labels": ["F=1", "F=2"]}],
        "value": {"name": "population", "validity": ["state"]}});
    let mut service = Service::new();
    service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
    service.execute(json!({"id": 2, "action": "add_panel", "panel": "populations", "signal": "populations", "kind": "curve"}));
    let drawn = service.execute(json!({"id": 3, "action": "run", "owner": "atom", "begin": {"record": {"scene": "test"}, "signals": [trace]},
        "commit": [{"signal": "populations", "ordinal": 0, "values": [1.0, 0.0, 0.5, 0.5, 0.25, 0.75],
            "record": {"sample_marks": {"beyond": [[1, 1]], "unread": [[2, 2]]}}}], "seal": {}}));
    assert!(drawn.fronts.contains_key("populations"), "{}", drawn.message);
    let folder = std::env::temp_dir().join(format!("zlc-saved-marks-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let saved = service.execute(json!({"id": 4, "action": "save", "panel": "populations", "path": folder.join("populations.png")}));
    let archive = saved.message["saved"].as_array().expect("the files written").iter()
        .filter_map(|file| file.as_str()).find(|file| file.ends_with(".npz")).expect("the archive").to_owned();
    let runtime = Runtime::new();
    let viewer = Science::new(runtime.clone(), Arc::new(|_| {}), Arc::new(|| {}), Arc::new(|_| {}));
    let decoded = viewer.open(&archive).unwrap();
    assert_eq!(decoded.info["sections"][SAVED_SAMPLE_MARKS]["data"], json!({"beyond": [[1, 1]], "unread": [[2, 2]]}));
    let opened = MountedArchive::mount(runtime, decoded, vec!["p".into()]).unwrap();
    let read = opened.inputs().remove(0).read.expect("the reopened dataset's read");
    assert_eq!(Source::from_read(&read).unwrap().marked_rows(3), MarkedRows { beyond: vec![1], unread: vec![2] });
    let _ = std::fs::remove_dir_all(&folder);
}
