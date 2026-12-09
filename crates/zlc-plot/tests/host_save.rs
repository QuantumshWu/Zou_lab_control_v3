//! The plot host's Save figure (`host::service`, the `save` action): a panel as shown is written as its
//! picture and its archive, and the archive is a figure the viewer's reader opens.
use std::sync::Arc;

use serde_json::json;
use zlc_plot::configuration::resolve::Defaults;
use zlc_plot::fit::FitEngine;
use zlc_plot::host::service::Service;
use zlc_plot::session::EngineFitLayer;

#[test]
fn a_panel_is_saved_as_shown_and_its_archive_opens_as_a_figure() {
    let trace = json!({"signal": "populations", "storage": "latest", "repeat": [],
        "point": [{"id": "time", "name": "t", "role": "sample-time", "unit": "us", "values": [0.0, 1.0, 2.0]}],
        "cell": [{"id": "state", "name": "state", "role": "site", "labels": ["F=1", "F=2"]}],
        "value": {"name": "population", "validity": ["state"]}});
    let mut service = Service::new();
    service.execute(json!({"id": 1, "action": "ready", "dpr": 1.0}));
    service.execute(json!({"id": 2, "action": "add_panel", "panel": "populations", "signal": "populations", "kind": "curve"}));
    let drawn = service.execute(json!({"id": 3, "action": "run", "owner": "atom", "begin": {"record": {"scene": "test"}, "signals": [trace]},
        "commit": [{"signal": "populations", "ordinal": 0, "values": [1.0, 0.0, 0.5, 0.5, 0.25, 0.75]}], "seal": {}}));
    assert!(drawn.fronts.contains_key("populations"), "{}", drawn.message);
    let folder = std::env::temp_dir().join(format!("zlc-host-save-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    let path = folder.join("populations.png");
    let saved = service.execute(json!({"id": 4, "action": "save", "panel": "populations", "path": path}));
    assert_eq!(saved.message["type"], "state", "{}", saved.message);
    let files: Vec<&str> = saved.message["saved"].as_array().expect("the files written").iter().map(|file| file.as_str().unwrap()).collect();
    assert_eq!(files.len(), 2, "{files:?}");
    assert!(files.iter().all(|file| std::path::Path::new(file).is_file()), "{files:?}");
    // A file already there is not written over unasked.
    let again = service.execute(json!({"id": 5, "action": "save", "panel": "populations", "path": path}));
    assert_eq!(again.message["saved"]["exists"].as_array().map(Vec::len), Some(2), "{}", again.message["saved"]);
    // The archive is a figure the viewer's reader opens, with the panel's data.
    let archive = files.iter().find(|file| file.ends_with(".npz")).expect("the archive");
    let opened = zlc_plot::figure::read_document(archive, Arc::new(EngineFitLayer::new(Arc::new(FitEngine::default()))), Arc::new(Defaults::default()), None)
        .unwrap_or_else(|error| panic!("{}", error.message));
    assert_eq!(opened.items.len(), 1);
    let _ = std::fs::remove_dir_all(&folder);
}
