//! Runtime data in plot panels, for any program that shows it (the lab desktop, the Atom
//! Workbench): given a Runtime and a Figure document, the panels' bindings to signals and the
//! reads they take (`panels`), a read as the document sees it (`read`), an image's live point
//! layer (`overlay`), and one document with its Runtime driven by a page's commands
//! (`service`). The program's own event loop decides when a document is executed, what it
//! accepts, and how the finished fronts reach its page.
pub mod overlay;
pub mod panels;
pub mod read;
pub mod service;
#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;

use crate::session::RgbaFront;

/// One front as PNG, exactly its pixels.
pub fn png(front: &RgbaFront) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut bytes, front.width, front.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder.write_header().map_err(|error| error.to_string())?;
        writer.write_image_data(front.pixels.as_slice()).map_err(|error| error.to_string())?;
    }
    Ok(bytes)
}
