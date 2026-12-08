//! Persistent read-only WebView mappings; per-frame borrow is a separate lifetime.
use std::collections::BTreeMap;
use serde_json::{Value, json};
use webview2_com::Microsoft::Web::WebView2::Win32::{
    ICoreWebView2Environment12, ICoreWebView2_17, ICoreWebView2SharedBuffer,
    COREWEBVIEW2_SHARED_BUFFER_ACCESS_READ_ONLY,
};
use windows_core::{Interface, HSTRING};
use wry::{WebView, WebViewExtWindows};
/// One composed RGBA8 front, shared (never copied) up to the WebView slot.
pub type Front = zlc_plot::session::RgbaFront;

/// Who else is shown what this window is (the desktop's browser sharing): told every picture.
pub trait Watcher {
    fn publish_front(&self, panel: &str, sequence: u64, front: &Front);
    fn retain(&self, panels: &[String]);
}

struct Slot { buffer: ICoreWebView2SharedBuffer, ready: bool, borrowed: Option<u64>, closed: bool }
struct Mapping {
    id: u64, panel: String, width: u32, height: u32,
    slots: Vec<Slot>, pending: Option<(u64, Front)>, retiring: bool, release_sent: bool,
}

pub struct Pixels {
    environment: ICoreWebView2Environment12,
    core: ICoreWebView2_17,
    mappings: BTreeMap<u64, Mapping>,
    current: BTreeMap<String, u64>,
    replacement: BTreeMap<String, (u64, Front)>,
    next_mapping: u64,
    failed: Option<String>,
    /// Browsers watching (share.rs): told every state and every picture the window is.
    share: Option<Box<dyn Watcher>>,
    /// What the page holds of the state (delta.rs).
    sent: std::cell::RefCell<crate::delta::Sent>,
}

impl Pixels {
    pub fn new(webview: &WebView) -> Result<Self, String> {
        let environment = webview.environment().cast().map_err(|e| format!("Shared pixel environment: {e}"))?;
        let core = unsafe { webview.controller().CoreWebView2() }.and_then(|x| x.cast())
            .map_err(|e| format!("Shared pixel presentation: {e}"))?;
        Ok(Self { environment, core, mappings: BTreeMap::new(), current: BTreeMap::new(),
            replacement: BTreeMap::new(), next_mapping: 1, failed: None, share: None, sent: Default::default() })
    }

    pub fn set_share(&mut self, share: impl Watcher + 'static) { self.share = Some(Box::new(share)); }

    /// A message that is not a state (frames, mappings, errors), as it is.
    pub fn send(&self, value: &Value) -> Result<(), String> {
        let _send = crate::trace::span("ui.message",||json!({"type":value["type"],"request":value["request"]}));
        let text = { let _serialize = crate::trace::span("ui.serialize", || json!({})); value.to_string() };
        self.post(&text)
    }

    /// A state message as the change since what this page was last told
    /// (delta.rs), of the sections it `reads`; nothing when that is nothing
    /// and the request is not its own (`owns`). Each section found changed is named to `changed`.
    pub fn send_state(&self, state: &Value, reads: impl Fn(&str) -> bool, owns: impl Fn(&Value) -> bool, changed: impl FnMut(&str)) -> Result<(), String> {
        let Some(object) = state.as_object().filter(|object| object.get("type").and_then(Value::as_str) == Some("state")) else { return self.send(state) };
        let text = { let _encode = crate::trace::span("ui.serialize", || json!({})); self.sent.borrow_mut().encode_noting(object, reads, owns, changed) };
        match text { Some(text) => self.post(&text), None => Ok(()) }
    }

    /// The page was (re)loaded: it holds no state and no mapping yet. The
    /// mappings the last page held went with it; its fronts come in new ones.
    pub fn page_loaded(&mut self) {
        self.sent.borrow_mut().reset();
        for mapping in std::mem::take(&mut self.mappings).into_values() {
            for slot in mapping.slots.into_iter().filter(|slot| !slot.closed) { let _ = unsafe { slot.buffer.Close() }; }
        }
        self.current.clear();
        self.replacement.clear();
    }

    /// A message already written as JSON. It goes as a string the page parses
    /// (transport.ts): posted as JSON, WebView2 parsed it once more on this,
    /// the window's, thread (~35 ms for a 500-period pulse's 1.3 MB).
    pub fn post(&self, text: &str) -> Result<(), String> {
        let _post = crate::trace::span("ui.post", || json!({"chars": text.len()}));
        unsafe { self.core.PostWebMessageAsString(&HSTRING::from(text)) }
            .map_err(|e| format!("UI message: {e}"))
    }

    pub fn submit(&mut self, panel: String, sequence: u64, front: Front) -> Result<(), String> {
        if let Some(share) = &self.share { share.publish_front(&panel, sequence, &front); }
        if let Some(error) = &self.failed { return Err(error.clone()); }
        let result = self.submit_inner(panel, sequence, front);
        if let Err(error) = &result { self.fail(error.clone()); }
        result
    }

    fn submit_inner(&mut self, panel: String, sequence: u64, front: Front) -> Result<(), String> {
        let existing = self.current.get(&panel).copied();
        let matching = existing.filter(|id| self.mappings.get(id)
            .is_some_and(|m| !m.retiring && m.width == front.width && m.height == front.height));
        let id = if let Some(id) = matching { id } else {
            if let Some(old) = existing {
                // Keep only the newest replacement front. A new geometry cannot
                // allocate another three mappings until the previous set is gone.
                self.replacement.insert(panel, (sequence, front));
                return self.retire(old);
            }
            if self.mappings.values().any(|mapping| mapping.retiring) {
                // Document changes obey the same credit as a resize: retain
                // only the desired document's fronts while old views drain.
                self.replacement.insert(panel, (sequence, front));
                return Ok(());
            }
            let id = self.next_mapping;
            self.next_mapping += 1;
            let bytes = u64::from(front.width) * u64::from(front.height) * 4;
            if bytes == 0 || bytes != front.pixels.byte_len() as u64 { return Err("Invalid CPU front extent".into()); }
            self.mappings.insert(id, Mapping { id, panel: panel.clone(), width: front.width, height: front.height,
                slots: Vec::new(), pending: None, retiring: false, release_sent: false });
            self.current.insert(panel.clone(), id);
            for index in 0..3 {
                let buffer = unsafe { self.environment.CreateSharedBuffer(bytes) }.map_err(|e| e.to_string())?;
                let metadata = HSTRING::from(json!({"type":"shared-rgba-map", "mapping":id,
                    "slot":index, "panel":panel, "width":front.width, "height":front.height,
                    "stride":front.width * 4, "byte_length":bytes}).to_string());
                self.mappings.get_mut(&id).unwrap().slots.push(Slot { buffer, ready: false, borrowed: None, closed: false });
                let slot = &self.mappings[&id].slots[index];
                unsafe { self.core.PostSharedBufferToScript(&slot.buffer, COREWEBVIEW2_SHARED_BUFFER_ACCESS_READ_ONLY, &metadata) }
                    .map_err(|e| e.to_string())?;
            }
            id
        };
        self.mappings.get_mut(&id).unwrap().pending = Some((sequence, front));
        self.flush(id)
    }

    fn flush(&mut self, id: u64) -> Result<(), String> {
        let mapping = self.mappings.get_mut(&id).ok_or("Pixel mapping no longer exists")?;
        if mapping.retiring {
            if !mapping.release_sent && mapping.slots.iter().all(|s| s.borrowed.is_none()) {
                mapping.release_sent = true;
                return self.send(&json!({"type":"release_mappings", "mapping":id}));
            }
            return Ok(());
        }
        let Some(slot_index) = mapping.slots.iter().position(|s| s.ready && s.borrowed.is_none()) else { return Ok(()); };
        let Some((sequence, front)) = mapping.pending.take() else { return Ok(()); };
        let slot = &mut mapping.slots[slot_index];
        let mut pointer = std::ptr::null_mut();
        unsafe { slot.buffer.Buffer(&mut pointer) }.map_err(|e| e.to_string())?;
        if pointer.is_null() { return Err("Shared pixel mapping is null".into()); }
        let copy_span = crate::trace::span("front.copy",||json!({"panel":mapping.panel,"sequence":sequence,"bytes":front.pixels.byte_len()}));
        // Only a free slot is written. The browser ACKs after putImageData,
        // never on notification receipt; that ACK ends this immutable borrow.
        unsafe { std::ptr::copy_nonoverlapping(front.pixels.as_slice().as_ptr(), pointer, front.pixels.byte_len()); }
        drop(copy_span);
        slot.borrowed = Some(sequence);
        let message = json!({"type":"frame", "mapping":mapping.id, "slot":slot_index,
            "panel":mapping.panel, "sequence":sequence, "width":mapping.width, "height":mapping.height});
        crate::trace::point("front.post",||message.clone());
        self.send(&message)
    }

    pub fn acknowledge(&mut self, command: &Value) -> Result<(), String> {
        if command["action"]=="frame_consumed" {crate::trace::point("front.ack",||command.clone());}
        if self.failed.is_some() { return Ok(()); }
        let result = self.acknowledge_inner(command);
        if let Err(error) = &result { self.fail(error.clone()); }
        result
    }

    fn acknowledge_inner(&mut self, command: &Value) -> Result<(), String> {
        let id = command["mapping"].as_u64().ok_or("Missing pixel mapping identity")?;
        let mapping = self.mappings.get_mut(&id).ok_or("Unknown pixel mapping")?;
        match command["action"].as_str().unwrap_or("") {
            "mappings_released" => {
                if !mapping.release_sent || mapping.slots.iter().any(|s| s.borrowed.is_some()) {
                    return Err("Pixel mappings released before pending frames were consumed".into());
                }
                let mapping = self.mappings.remove(&id).unwrap();
                for slot in mapping.slots { unsafe { slot.buffer.Close() }.map_err(|e| e.to_string())?; }
                self.current.remove(&mapping.panel);
                if !self.mappings.values().any(|mapping| mapping.retiring) {
                    let pending = std::mem::take(&mut self.replacement);
                    for (panel, (sequence, front)) in pending {
                        self.submit(panel, sequence, front)?;
                    }
                }
                return Ok(());
            }
            action => {
                let index = command["slot"].as_u64().ok_or("Missing pixel slot")? as usize;
                let slot = mapping.slots.get_mut(index).ok_or("Pixel slot out of bounds")?;
                match action {
                    "map_ready" if !slot.ready => slot.ready = true,
                    "frame_consumed" if slot.borrowed.is_some() && slot.borrowed == command["sequence"].as_u64() => slot.borrowed = None,
                    _ => return Err("Pixel acknowledgement does not match its outstanding lease".into()),
                }
            }
        }
        self.flush(id)
    }

    fn retire(&mut self, id: u64) -> Result<(), String> {
        if let Some(mapping) = self.mappings.get_mut(&id) {
            mapping.retiring = true;
            mapping.pending = None;
        }
        self.flush(id)
    }

    /// The window's page as it is on screen -- its controls and every
    /// presented plot front -- as PNG bytes (Chromium's own capture of what it
    /// composed). The page answers on this, the window's, thread; the answer is
    /// read and decoded, and `done` runs, off it (`off_thread`).
    pub fn capture(&self, done: impl FnOnce(Result<Vec<u8>, String>) + Send + 'static) -> Result<(), String> {
        let handler = webview2_com::CallDevToolsProtocolMethodCompletedHandler::create(Box::new(move |result, answer: String| {
            let result = result.map_err(|error| format!("Window capture: {error}"));
            off_thread(move || done(result.and_then(|()| decode_capture(&answer))));
            Ok(())
        }));
        unsafe { self.core.CallDevToolsProtocolMethod(&HSTRING::from("Page.captureScreenshot"), &HSTRING::from(r#"{"format":"png"}"#), &handler) }
            .map_err(|error| format!("Window capture: {error}"))
    }

    pub fn retain_panels(&mut self, panels: &[String]) -> Result<(), String> {
        if let Some(share) = &self.share { share.retain(panels); }
        self.replacement.retain(|key, _| panels.contains(key));
        let obsolete: Vec<_> = self.current.iter().filter(|(key,_)| !panels.contains(key)).map(|(key,id)| (key.clone(),*id)).collect();
        for (_key,id) in obsolete { self.retire(id)?; }
        Ok(())
    }

    fn fail(&mut self, error: String) {
        if self.failed.is_some() { return; }
        self.failed = Some(error);
        self.replacement.clear();
        for mapping in self.mappings.values_mut() {
            mapping.pending = None;
            mapping.retiring = true;
            // A failed post cannot prove whether the receiver saw the frame.
            // Stop ALL writes; never clear its lease and reuse the memory.
            for slot in &mut mapping.slots {
                if let Err(error) = unsafe { slot.buffer.Close() } { eprintln!("Pixel failure cleanup: {error}"); }
                slot.closed = true;
            }
        }
        for id in self.mappings.keys() {
            if let Err(error) = self.send(&json!({"type":"release_mappings", "mapping":id})) {
                eprintln!("Cannot release failed browser mapping: {error}");
            }
        }
    }
}

/// The page's answer to `Page.captureScreenshot`: its PNG, carried as standard base64.
fn decode_capture(answer: &str) -> Result<Vec<u8>, String> {
    use base64::Engine;
    let answer: Value = serde_json::from_str(answer).map_err(|error| format!("Window capture: {error}"))?;
    let data = answer["data"].as_str().ok_or("Window capture returned no image")?;
    base64::engine::general_purpose::STANDARD.decode(data).map_err(|error| format!("Window capture is not base64: {error}"))
}

/// Work the window's thread hands off -- a picture's decoding, encoding and writing -- done in turn on
/// a thread of its own (`zlc-image`), so the windows' turns never wait on a file or a codec. Were that
/// thread gone, the work is done here: no answer is ever lost.
pub fn off_thread(job: impl FnOnce() + Send + 'static) {
    type Job = Box<dyn FnOnce() + Send>;
    static LANE: std::sync::OnceLock<std::sync::Mutex<std::sync::mpsc::Sender<Job>>> = std::sync::OnceLock::new();
    let lane = LANE.get_or_init(|| {
        let (sender, jobs) = std::sync::mpsc::channel::<Job>();
        let _ = std::thread::Builder::new().name("zlc-image".into()).spawn(move || { for job in jobs { job(); } });
        std::sync::Mutex::new(sender)
    });
    let sent = lane.lock().unwrap_or_else(|error| error.into_inner()).send(Box::new(job));
    if let Err(std::sync::mpsc::SendError(job)) = sent { job(); }
}

/// One front as PNG, exactly its pixels.
pub fn png(front: &Front) -> Result<Vec<u8>, String> {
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

/// A PNG's width and height (its IHDR).
pub fn png_size(png: &[u8]) -> Option<(u32, u32)> {
    let size = |at: usize| png.get(at..at + 4).map(|bytes| u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
    (png.starts_with(b"\x89PNG")).then(|| Some((size(16)?, size(20)?))).flatten()
}

impl Drop for Pixels {
    fn drop(&mut self) {
        // Window destruction stops writes; Close releases only native mappings.
        // WebView-owned readonly mappings remain valid until its page is destroyed.
        for mapping in self.mappings.values() {
            for slot in &mapping.slots {
                if !slot.closed {
                    if let Err(error) = unsafe { slot.buffer.Close() } { eprintln!("Pixel cleanup: {error}"); }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A window's picture is decoded and written on the image thread, never on the window's.
    #[test]
    fn a_capture_is_decoded_and_written_off_the_window_thread() {
        let png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\x03\0\0\0\x02\x08\x06\0\0\0".to_vec();
        use base64::Engine;
        let answer = json!({"data": base64::engine::general_purpose::STANDARD.encode(&png)}).to_string();
        assert_eq!(decode_capture(&answer), Ok(png.clone()));
        assert!(decode_capture(r#"{"data": "not base64!"}"#).is_err());
        assert!(decode_capture("{}").is_err());
        let (told, heard) = std::sync::mpsc::channel();
        let caller = std::thread::current().id();
        off_thread(move || { let _ = told.send((std::thread::current().name().map(str::to_owned), std::thread::current().id(), png_size(&png))); });
        let (name, thread, size) = heard.recv_timeout(std::time::Duration::from_secs(10)).expect("the image thread answers");
        assert_eq!((name.as_deref(), size), (Some("zlc-image"), Some((3, 2))));
        assert_ne!(thread, caller);
    }
}
