#[allow(dead_code)] // The desktop's Pulse/offline entry points are not used by host fixtures.
#[path = "../../../zlc-desktop/src/plugin_services.rs"]
mod application;
pub use application::install;

/// The desktop's offline `run.fit` (an analysis called outside a run), which the services above
/// name beside them: no host fixture fits, and the plugin host does not build the fitting engine.
mod run_fit {
    pub fn offline_answer(_params: &serde_json::Value) -> Result<serde_json::Value, String> {
        Err("run.fit is the desktop's; the plugin host's fixtures have no fitting engine".into())
    }
}
