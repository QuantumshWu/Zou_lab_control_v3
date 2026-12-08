//! A Runtime read as the Figure document sees it.
use std::sync::Arc;

use zlc_core::runtime::Read;
use zlc_plot::document::DocumentRead;
use zlc_plot::projection::Source;
use zlc_plot::session::ImagePointOverlay;

/// A Runtime read as the document sees it: the planes viewed in place.
#[derive(Clone)]
pub struct HostRead { pub read: Read, source: Arc<Source>, pub overlay: Option<Option<Arc<ImagePointOverlay>>> }

impl HostRead {
    pub fn new(read: Read) -> Result<Self,String> {
        let source = Source::from_read(&read).map_err(|error| error.to_string())?;
        Ok(Self { read, source: Arc::new(source), overlay: None })
    }
}

impl DocumentRead for HostRead {
    fn source(&self) -> &Arc<Source> { &self.source }
    fn provenance_json(&self) -> String { self.read.provenance().to_string() }
    fn image_overlay(&self) -> Option<Option<Arc<ImagePointOverlay>>> { self.overlay.clone() }
}
