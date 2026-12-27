//! v2's top-level windows -- Devices@Zou lab, TaskConsole@Zou lab,
//! PulseGUI@Zou lab, one FigureViewer@Zou lab per opened Figure, and each
//! device's own control and log window -- each a native window with its own
//! WebView2 page (`index.html?window=<key>&base=<first request>`), its own
//! document's state and its own plot fronts, all sharing the one core. The
//! window opening first is Devices (v2's experiment entry); every other is made
//! when it is first shown, as v2 made its windows, on the first one's WebView2
//! environment.
//!
//! Started without windows (`--headless`) nothing comes on screen: each of these is a document alone, drawn at a
//! device ratio of 1 and told to no page. Its commands, its pictures and its states are the same ones.
use std::path::PathBuf;

use serde_json::Value;
use tao::{dpi::{LogicalSize, PhysicalPosition}, event_loop::{EventLoopProxy, EventLoopWindowTarget},
          platform::windows::{WindowBuilderExtWindows, WindowExtWindows}, window::{Window, WindowBuilder, WindowId}};
use webview2_com::Microsoft::Web::WebView2::Win32::ICoreWebView2Environment;
use wry::{PageLoadEvent, WebContext, WebView, WebViewBuilder, WebViewBuilderExtWindows, WebViewExtWindows};

use crate::{chrome, dialog::{Answer, Answered, Ask, Dialogs, Spec}, frame, pixels::Pixels, science::Front, AppEvent};

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Kind {
    Devices, TaskConsole, PulseEditor,
    /// One per opened Figure, numbered as opened (its document is the same number).
    FigureViewer(u32),
    /// A device's control window (v2 open_device_control) and its log window.
    Control(String), Log(String),
    /// A run's point review (v2 PointReviewView in its FluentDialogWindow), by node.
    Review(String),
    /// A device's own editor, the window its Control opens (its `control_window`), by device:
    /// an SLM's SLM Editor (v2 open_slm_control), an addressing card's Addressing Editor.
    Editor(Editor, String),
    /// installation.exe's one window (installer.rs).
    Installer,
}

const VIEWER: &str = "figure-viewer-";

/// The device editors: each is a device's `control_window`, its page's view, its window's title and the
/// `device.notice` its device tells its state by. The draft and its rules are the device's (its editor_*
/// commands); the window shows what the notice says and sends what the operator does.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd)]
pub enum Editor { Slm, Addressing }

impl Editor {
    pub const ALL: [Editor; 2] = [Editor::Slm, Editor::Addressing];
    /// The `control_window` a device declares, the page's view and the window name's prefix.
    pub fn window(self) -> &'static str { match self { Editor::Slm => "slm-editor", Editor::Addressing => "addressing-editor" } }
    /// After the device's role in the caption.
    fn title(self) -> &'static str { match self { Editor::Slm => "SLM Editor", Editor::Addressing => "Addressing Editor" } }
    /// The `device.notice` name its device tells its state by.
    pub fn notice(self) -> &'static str { match self { Editor::Slm => "slm_editor", Editor::Addressing => "addressing_editor" } }
    pub fn of_notice(name: &str) -> Option<Editor> { Editor::ALL.into_iter().find(|editor| editor.notice() == name) }
}

impl Kind {
    /// The name MCP and acceptance scripts address the window by.
    pub fn key(&self) -> String {
        match self {
            Kind::Devices => "devices".into(), Kind::TaskConsole => "task-console".into(), Kind::PulseEditor => "pulse-editor".into(),
            Kind::FigureViewer(n) => format!("{VIEWER}{n}"), Kind::Control(device) => format!("control:{device}"), Kind::Log(device) => format!("log:{device}"),
            Kind::Review(node) => format!("review:{node}"), Kind::Editor(editor, device) => format!("{}:{device}", editor.window()),
            Kind::Installer => "installation".into(),
        }
    }
    /// The window a client names.
    pub fn named(name: &Value) -> Result<Kind, String> {
        name.as_str().and_then(Kind::parse).ok_or_else(|| format!("No window is called {name}: the names are devices, task-console, pulse-editor, figure-viewer-<n>, control:<device>, log:<device>, \
            slm-editor:<device>, addressing-editor:<device> and review:<node>"))
    }
    pub fn parse(key: &str) -> Option<Kind> {
        match key {
            "devices" => Some(Kind::Devices), "task-console" => Some(Kind::TaskConsole), "pulse-editor" => Some(Kind::PulseEditor),
            "installation" => Some(Kind::Installer),
            _ => key.strip_prefix(VIEWER).and_then(|n| n.parse().ok()).map(Kind::FigureViewer)
                .or_else(|| key.strip_prefix("control:").filter(|device| !device.is_empty()).map(|device| Kind::Control(device.into())))
                .or_else(|| key.strip_prefix("log:").filter(|device| !device.is_empty()).map(|device| Kind::Log(device.into())))
                .or_else(|| key.strip_prefix("review:").filter(|node| !node.is_empty()).map(|node| Kind::Review(node.into())))
                .or_else(|| Editor::ALL.into_iter().find_map(|editor| key.strip_prefix(editor.window())?.strip_prefix(':')
                    .filter(|device| !device.is_empty()).map(|device| Kind::Editor(editor, device.into())))),
        }
    }
    /// v2's window titles; a device's windows are named by its page (`<role> control`, `<role> log@Zou lab`).
    pub fn title(&self) -> String {
        match self {
            Kind::Devices => "Devices@Zou lab".into(), Kind::TaskConsole => "TaskConsole@Zou lab".into(), Kind::PulseEditor => "PulseGUI@Zou lab".into(),
            Kind::FigureViewer(_) => "FigureViewer@Zou lab".into(), Kind::Control(device) => format!("{device} control"), Kind::Log(device) => format!("{device} log@Zou lab"),
            // Until its page names it with the request's own title.
            Kind::Review(_) => "Review".into(),
            Kind::Editor(editor, device) => format!("{device} {}", editor.title()),
            Kind::Installer => "Installation@Zou lab".into(),
        }
    }
    /// The page's view and what it is of.
    fn page(&self) -> String {
        match self {
            Kind::FigureViewer(n) => format!("figure-viewer&document={n}"),
            Kind::Control(device) => format!("control&device={}", encode(device)),
            Kind::Log(device) => format!("log&device={}", encode(device)),
            Kind::Review(node) => format!("review&node={}", encode(node)),
            Kind::Editor(editor, device) => format!("{}&device={}", editor.window(), encode(device)),
            other => other.key(),
        }
    }
    /// The state sections its view reads: its own document, the workbench's for the bench windows.
    /// A Figure Viewer is sent its document by itself (main.rs viewer_message).
    fn reads(&self, section: &str) -> bool {
        match self {
            Kind::TaskConsole => !matches!(section, "pulse" | "viewer" | "viewers" | "device_types"),
            Kind::Devices => !matches!(section, "pulse" | "viewer" | "viewers" | "panels" | "signals" | "document" | "plot_kinds" | "node_types"),
            Kind::PulseEditor => section == "pulse",
            Kind::Control(_) | Kind::Log(_) => section == "devices",
            Kind::FigureViewer(_) => false,
            Kind::Review(_) => matches!(section, "logic" | "panels" | "plot_kinds" | "signals"),
            // Its own state (and an SLM's pictures) come by themselves (main.rs); the device row says its role.
            Kind::Editor(..) => section == "devices",
            Kind::Installer => section.starts_with("installation"),
        }
    }
}

fn encode(text: &str) -> String { text.bytes().map(|byte| if byte.is_ascii_alphanumeric() || b"-_.".contains(&byte) { (byte as char).to_string() } else { format!("%{byte:02X}") }).collect() }

/// Which window draws a panel's fronts: a Figure's `figure-<n>-…` panels its viewer's.
pub fn owner(panel: &str) -> Kind {
    if panel == crate::pulse_host::PREVIEW_PANEL { return Kind::PulseEditor; }
    if let Some(node) = panel.strip_prefix(crate::panels::REVIEW_PREFIX) { return Kind::Review(node.into()); }
    if let Some(device) = crate::slm_host::device_of(panel) { return Kind::Editor(Editor::Slm, device.into()); }
    match crate::panels::viewer_of(panel) { Some(n) => Kind::FigureViewer(n), None => Kind::TaskConsole }
}

/// A window is made hidden and comes on screen once its page has drawn its first whole state (`painted`,
/// the page's `window_ready`) and someone asked to see it (`wanted`): never empty, never half laid out.
/// What is addressed to a window before its page is up (`waiting`) is given to it when it is (`page_up`).
pub struct AppWindow { kind: Kind, screen: Option<Screen>, pub ready: bool, first_request: u64,
                       painted: bool, wanted: bool, waiting: std::cell::RefCell<Vec<Waiting>> }

/// What of it is on the screen; none of a program started without windows.
/// Fields drop in order: the page's mappings, the page, then its window.
struct Screen { pixels: Pixels, _webview: WebView, window: Window }

/// A message for a page not yet up: one for it alone (`send_to`), or a state answering one of its requests (`send`).
enum Waiting { Whole(Value), Reply(Value) }

impl AppWindow {
    fn owns_request(&self, request: u64) -> bool { (self.first_request..self.first_request + REQUESTS).contains(&request) }
    /// On screen, or about to be: once its page has drawn. Without windows, open.
    fn visible(&self) -> bool { self.screen.as_ref().map_or(self.wanted, |screen| screen.window.is_visible() || (self.wanted && !self.painted)) }
}

/// What asks for a window's picture or place is told when there are no windows.
pub const NO_WINDOWS: &str = "This Zou lab control was started without windows (--headless): there is none to show. get_panel_image has each panel's picture";

/// Each window numbers its commands from its own base, so answers never cross windows
/// (remote clients' start at remote::FIRST_REMOTE_REQUEST, past every window's).
const REQUESTS: u64 = 1_000_000_000_000;

/// Where a window asked to be shown stands (`Windows::showing`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Showing { Shown, Drawing, Hidden, Gone }

/// What every window is made with; `headless`: none is.
pub struct Setup { pub ui_root: PathBuf, pub browser_args: String, pub devtools: bool, pub parked: Option<PhysicalPosition<i32>>, pub headless: bool }

/// Browser sharing (share.rs) shows the Task Console window: its states and its pictures.
/// Every page shares the first one's WebView2 environment (its browser process): a window made later is only its controller.
pub struct Windows { open: Vec<AppWindow>, context: WebContext, setup: Setup, proxy: EventLoopProxy<AppEvent>, share: Option<crate::share::Share>, made: u64,
                     environment: Option<ICoreWebView2Environment>, dialogs: Dialogs }

impl Windows {
    pub fn new(context: WebContext, setup: Setup, proxy: EventLoopProxy<AppEvent>) -> Self { Self { open: Vec::new(), context, setup, proxy, share: None, made: 0, environment: None, dialogs: Default::default() } }

    pub fn set_share(&mut self, share: crate::share::Share) { self.share = Some(share); }

    /// Whether the program was started without windows.
    pub fn headless(&self) -> bool { self.setup.headless }

    /// Make `kind`'s window unless it exists: hidden, and shown (`visible`) once its page has drawn its first whole state.
    pub fn make(&mut self, kind: &Kind, target: &EventLoopWindowTarget<AppEvent>, visible: bool) -> Result<(), String> {
        if self.get(kind).is_some() { return Ok(()); }
        if self.made + 1 >= crate::remote::FIRST_REMOTE_REQUEST / REQUESTS { return Err("Too many windows were opened in this session".into()); }
        let _made = crate::trace::span("window.make", || serde_json::json!({"window": kind.key(), "visible": visible}));
        self.made += 1;
        let first_request = self.made * REQUESTS;
        let screen = if self.setup.headless {
            // No page loads: what a page says when it is up is said here, and the document is drawn.
            let _ = self.proxy.send_event(AppEvent::Command { window: Some(kind.clone()), command: serde_json::json!({"id": 0, "action": "ready", "dpr": 1.0}) });
            None
        } else { Some(self.screen(kind, target, first_request)?) };
        self.open.push(AppWindow { kind: kind.clone(), screen, ready: false, first_request, painted: false, wanted: visible, waiting: Default::default() });
        self.admit();
        Ok(())
    }

    /// `kind`'s native window, hidden, and its page, loading.
    fn screen(&mut self, kind: &Kind, target: &EventLoopWindowTarget<AppEvent>, first_request: u64) -> Result<Screen, String> {
        let window = WindowBuilder::new().with_title(kind.title()).with_visible(false)
            .with_window_icon(chrome::icon()).with_taskbar_icon(chrome::icon())
            .with_inner_size(LogicalSize::new(1160.0, 820.0)).build(target).map_err(|error| error.to_string())?;
        // v2's frameless FluentWindow: the page draws the title bar, the frame keeps the rest.
        let (caption_proxy, caption_kind) = (self.proxy.clone(), kind.clone());
        frame::install(&window, move |message| { let _ = caption_proxy.send_event(AppEvent::Caption { window: caption_kind.clone(), message }); })?;
        // v2's sizes: a screen fit, a device log at 0.45 of it, a control half its width (then its content's height),
        // each centred on the screen; a point review is a dialog, centred on the Task Console it came from.
        match kind {
            Kind::Log(_) => chrome::place_fraction(&window, 0.45),
            Kind::Control(_) => chrome::place_snug(&window, None),
            Kind::Installer => chrome::place_fraction(&window, 0.75),
            _ => chrome::place(&window),
        }
        let parent = matches!(kind, Kind::Review(_)).then(|| self.window(&Kind::TaskConsole)).flatten().filter(|parent| parent.is_visible());
        if let Some(parent) = parent { chrome::centre_on(&window, parent, self.setup.parked.is_none()); }
        // Automated runs park every window off the screens (ZLC_V3_WINDOW_AT=x,y); a dialog on its parked parent already is.
        if let Some(position) = self.setup.parked.filter(|_| parent.is_none()) { window.set_outer_position(position); }
        let root = self.setup.ui_root.clone();
        let (title_proxy, command_proxy, load_proxy) = (self.proxy.clone(), self.proxy.clone(), self.proxy.clone());
        let (title_kind, command_kind, load_kind) = (kind.clone(), kind.clone(), kind.clone());
        let builder = WebViewBuilder::new_with_web_context(&mut self.context)
            .with_devtools(self.setup.devtools)
            .with_custom_protocol("zlc".into(), move |_webview, request| serve(&root, &request))
            .with_navigation_handler(|url| url.starts_with("http://zlc.localhost/") || url.starts_with("zlc://localhost/"))
            // The page names what it shows after v2's title; the caption says it.
            .with_document_title_changed_handler(move |title| { let _ = title_proxy.send_event(AppEvent::Title { window: title_kind.clone(), title }); })
            // Loaded: a page whose script never said `ready` failed before its own fallback could (windows `loaded`).
            .with_on_page_load_handler(move |event, _| if matches!(event, PageLoadEvent::Finished) { let _ = load_proxy.send_event(AppEvent::PageLoaded(load_kind.clone())); })
            .with_ipc_handler(move |request| {
                let event = match serde_json::from_str(request.body()) {
                    Ok(command) => AppEvent::Command { window: Some(command_kind.clone()), command },
                    Err(error) => AppEvent::InvalidMessage(error.to_string()),
                };
                let _ = command_proxy.send_event(event);
            })
            // Every page of one environment is made with the same arguments.
            .with_additional_browser_args(&self.setup.browser_args).with_browser_accelerator_keys(false)
            .with_url(format!("zlc://localhost/index.html?window={}&base={first_request}", kind.page()));
        let builder = match &self.environment { Some(environment) => builder.with_environment(environment.clone()), None => builder };
        let webview = { let _built = crate::trace::span("window.webview", || serde_json::json!({"window": kind.key()})); builder.build(&window).map_err(|error| error.to_string())? };
        if self.environment.is_none() { self.environment = Some(webview.environment()); }
        // The caption window above the page's own.
        frame::raise(&window);
        Ok(Screen { pixels: Pixels::new(&webview)?, _webview: webview, window })
    }

    /// Show `kind` in front (made now if it was not). A window whose page has drawn its first whole state is
    /// shown at once; one just made is shown when its page says so (`page_ready`). It is made the active window
    /// on the next turn (`activate`): activating it -- the focus moving into its page -- took 20-40 ms of this
    /// turn, before the answer to whoever asked could go out.
    pub fn show(&mut self, kind: &Kind, target: &EventLoopWindowTarget<AppEvent>) -> Result<(), String> {
        crate::trace::point("window.show", || serde_json::json!({"window": kind.key(), "made": self.get(kind).is_some()}));
        self.make(kind, target, true)?;
        let shown = self.get_mut(kind).expect("made");
        shown.wanted = true;
        if shown.painted { self.reveal(kind); }
        Ok(())
    }

    /// `kind`'s page has drawn its first whole state (its `window_ready`): shown now if it was asked for.
    pub fn page_ready(&mut self, kind: &Kind) {
        crate::trace::point("window.painted", || serde_json::json!({"window": kind.key()}));
        let Some(shown) = self.get_mut(kind) else { return };
        shown.painted = true;
        if shown.wanted { self.reveal(kind); }
    }

    /// `kind`'s page has loaded (its load event, after its scripts ran). A page that never said `ready` failed before
    /// its own fallback (shell.ts) could run -- a script that did not load or threw at the start: it is shown as it
    /// stands, so no window stays hidden because of its page.
    pub fn loaded(&mut self, kind: &Kind) {
        if self.get(kind).is_some_and(|window| !window.ready && !window.painted) {
            zlc_core::journal::note_with("app", "window_unstarted", || serde_json::json!({"window": kind.key()}));
            self.page_ready(kind);
        }
    }

    /// Where `kind` stands for whoever asked to see it: on screen, still drawing its first state, or neither.
    pub fn showing(&self, kind: &Kind) -> Showing {
        match self.get(kind) {
            None => Showing::Gone,
            Some(AppWindow { screen: Some(screen), .. }) if screen.window.is_visible() => Showing::Shown,
            Some(window) if window.wanted && !window.painted => Showing::Drawing,
            Some(_) => Showing::Hidden,
        }
    }

    fn reveal(&self, kind: &Kind) {
        if let Some(window) = self.window(kind) { chrome::set_visible(window, true); }
        let _ = self.proxy.send_event(AppEvent::Activate(kind.clone()));
    }

    /// The second half of `show`, unless the window was hidden again meanwhile. While a point review is open it is that
    /// which comes to the front: the one that takes input.
    pub fn activate(&self, kind: &Kind) {
        let front = if matches!(kind, Kind::Review(_)) { kind } else { self.review().unwrap_or(kind) };
        if let Some(window) = self.window(front).filter(|window| window.is_visible()) { window.set_focus(); }
    }

    /// Whether any window is on screen or about to be (the application ends with its last, as v2's did).
    pub fn any_visible(&self) -> bool { self.open.iter().any(AppWindow::visible) }

    pub fn hide(&mut self, kind: &Kind) {
        if let Some(window) = self.get_mut(kind) { window.wanted = false; }
        if let Some(window) = self.window(kind) { chrome::set_visible(window, false); }
    }
    /// Ask the operator, in the window that gave it, for the path `ask` waits for: its answer comes back as an event
    /// (`Answered`). A client (`operator` false) or a run is refused.
    pub fn ask(&mut self, spec: Spec, ask: Ask, operator: bool) -> Result<(), String> {
        let (parent, proxy) = (self.hwnd(ask.window()), self.proxy.clone());
        self.dialogs.ask(parent, spec, ask, operator, move |ask, answer| { let _ = proxy.send_event(AppEvent::Answered { ask, answer }); })
    }
    /// `ask`'s dialog has ended: what its answer leads to. Windows let its window have input and brought it to the front
    /// by that, whatever else is open.
    pub fn answered(&mut self, ask: Ask, answer: Answer) -> Answered {
        let answered = self.dialogs.answered(ask, answer);
        self.admit();
        if let Some(review) = self.review() { self.activate(review); }
        answered
    }
    /// The point review that is open, if one is.
    fn review(&self) -> Option<&Kind> { self.kinds().find(|kind| matches!(kind, Kind::Review(_))) }
    /// Whether `kind`'s window takes input: not while its own file dialog is open, nor, unless it is one, while a point
    /// review is (v2's review dialog was application modal).
    fn takes_input(&self, kind: &Kind) -> bool { !self.dialogs.open(kind) && (matches!(kind, Kind::Review(_)) || self.review().is_none()) }
    /// Each window told whether it takes input: as one is made or goes, and as a dialog ends.
    fn admit(&self) { for (kind, screen) in self.screens() { screen.window.set_enable(self.takes_input(kind)); } }
    /// The window and its page are gone (v2: a closed log, a closed Figure).
    pub fn close(&mut self, kind: &Kind) {
        let Some(at) = self.open.iter().position(|window| window.kind == *kind) else { return };
        let closed = self.open.remove(at);
        // Before a review itself goes: the window it came from is then the one in front.
        self.admit();
        drop(closed);
    }
    pub fn get(&self, kind: &Kind) -> Option<&AppWindow> { self.open.iter().find(|window| window.kind == *kind) }
    /// Whether what is said to `kind`'s page now is said: the page is up and has it, or it is said to nobody, without windows.
    pub fn hears(&self, kind: &Kind) -> bool { self.headless() || self.get(kind).is_some_and(|window| window.ready) }
    fn get_mut(&mut self, kind: &Kind) -> Option<&mut AppWindow> { self.open.iter_mut().find(|window| window.kind == *kind) }
    fn window(&self, kind: &Kind) -> Option<&Window> { Some(&self.get(kind)?.screen.as_ref()?.window) }
    fn screens(&self) -> impl Iterator<Item = (&Kind, &Screen)> { self.open.iter().filter_map(|window| Some((&window.kind, window.screen.as_ref()?))) }
    pub fn kinds(&self) -> impl Iterator<Item = &Kind> { self.open.iter().map(|window| &window.kind) }
    pub fn kind_of(&self, id: WindowId) -> Option<Kind> { self.screens().find(|(_, screen)| screen.window.id() == id).map(|(kind, _)| kind.clone()) }
    /// A dialog's parent: the window that asked, else the one in front.
    fn hwnd(&self, kind: Option<&Kind>) -> isize {
        kind.and_then(|kind| self.window(kind)).or_else(|| self.screens().map(|(_, screen)| &screen.window).find(|window| window.is_visible()))
            .or_else(|| self.screens().next().map(|(_, screen)| &screen.window)).map_or(0, |window| window.hwnd())
    }
    /// The windows on screen or hidden, in the order they were made.
    pub fn describe(&self) -> Value {
        Value::Array(self.screens().map(|(kind, Screen { window, .. })| { let size = window.inner_size();
            serde_json::json!({"window": kind.key(), "title": window.title(), "visible": window.is_visible(), "size": [size.width, size.height]}) }).collect())
    }

    /// A control window as tall as its content (v2's snug fit), once the page has measured it.
    pub fn fit(&self, kind: &Kind, content_width: f64, content_height: f64) {
        if let Some(window) = self.window(kind) {
            chrome::place_snug(window, Some((content_width, content_height)));
            if let Some(position) = self.setup.parked { window.set_outer_position(position); }
        }
    }

    pub fn set_title(&self, kind: &Kind, title: &str) { if let Some(window) = self.window(kind) { window.set_title(title); } }

    /// Its title bar as its page draws it: the window's width and whether it is maximized.
    pub fn caption(&self, kind: &Kind) -> Option<Value> { frame::caption(self.window(kind)?) }

    /// `kind`'s window as it is on screen, a PNG (`Pixels::capture`).
    pub fn capture(&self, kind: &Kind, done: impl FnOnce(Result<Vec<u8>, String>) + Send + 'static) -> Result<(), String> {
        if self.setup.headless { return Err(NO_WINDOWS.into()); }
        self.get(kind).and_then(|window| window.screen.as_ref()).ok_or_else(|| format!("The window {} is not open", kind.key()))?.pixels.capture(done)
    }

    /// What a page says of its own picture mappings.
    pub fn acknowledge(&mut self, kind: &Kind, command: &Value) -> Result<(), String> {
        match self.get_mut(kind).and_then(|window| window.screen.as_mut()) { Some(screen) => screen.pixels.acknowledge(command), None => Ok(()) }
    }

    /// One state message to every page, each told what changed in the
    /// sections its view reads (delta.rs); a page with nothing new in it and
    /// no request of its own is not sent it. A page just up holds nothing: it
    /// is told every section it reads.
    pub fn send(&self, state: &Value) -> Result<(), String> {
        if let Some(share) = self.share.as_ref().filter(|_| state["type"] == "state") { share.publish_state(state); }
        let mut changed = std::collections::BTreeSet::new();
        let mut sent = Ok(());
        for window in &self.open {
            let Some(screen) = &window.screen else { continue };
            // A page not yet up holds nothing to be told; only an answer to its own request (sent before its `ready`) waits for it.
            if !window.ready {
                if state["request"].as_u64().is_some_and(|request| window.owns_request(request)) { window.waiting.borrow_mut().push(Waiting::Reply(state.clone())); }
                continue;
            }
            let told = screen.pixels.send_state(state, |section| window.kind.reads(section),
                |request| request.as_u64().is_some_and(|request| window.owns_request(request)), |section| { changed.insert(section.to_owned()); });
            if sent.is_ok() { sent = told; }
        }
        // The journal is told what the windows are: the changes, and the reply a message carries. Its
        // own thread compares the sections a page found changed and those no page reads (state_journal.rs).
        crate::state_journal::say(state, |section| changed.contains(section)
            || !self.open.iter().any(|window| window.screen.is_some() && window.ready && window.kind.reads(section)));
        sent
    }

    /// A message for one page whole (its document, a reply only it asked for): always sent.
    pub fn send_to(&self, kind: &Kind, value: &Value) -> Result<(), String> {
        if let Some(share) = self.share.as_ref().filter(|_| *kind == Kind::TaskConsole && value["type"] == "state") { share.publish_state(value); }
        let Some((window, screen)) = self.get(kind).and_then(|window| Some((window, window.screen.as_ref()?))) else { return Ok(()) };
        if window.ready { return screen.pixels.send_state(value, |_| true, |_| true, |_| {}); }
        // Its page is not up yet: it is given this when it is (`page_up`), in order -- but a state that answers
        // nothing, which the whole state its page is given when up already holds.
        if value["type"] != "state" || value["request"].as_u64().is_some_and(|request| request != 0) { window.waiting.borrow_mut().push(Waiting::Whole(value.clone())); }
        Ok(())
    }

    /// `kind`'s page is (again) up -- its `ready`: it holds no state and no pixel mapping yet, and is given,
    /// in order, what was addressed to it meanwhile (a page asked for, an answer to a request it sent first).
    pub fn page_up(&mut self, kind: &Kind) -> Result<(), String> {
        let Some(window) = self.get_mut(kind) else { return Ok(()) };
        window.ready = true;
        if let Some(screen) = &mut window.screen { screen.pixels.page_loaded(); }
        let (window, Some(screen)) = (&*window, &window.screen) else { return Ok(()) };
        let mut sent = Ok(());
        for message in window.waiting.take() {
            let told = match &message {
                Waiting::Whole(value) => screen.pixels.send_state(value, |_| true, |_| true, |_| {}),
                Waiting::Reply(state) => screen.pixels.send_state(state, |section| window.kind.reads(section),
                    |request| request.as_u64().is_some_and(|request| window.owns_request(request)), |_| {}),
            };
            if sent.is_ok() { sent = told; }
        }
        sent
    }

    /// A panel's front goes to the window that shows the panel (and the Task Console's to the browsers watching it).
    pub fn submit(&mut self, panel: String, sequence: u64, front: Front) -> Result<(), String> {
        let shown_in = owner(&panel);
        let Some(window) = self.open.iter_mut().find(|window| window.kind == shown_in && window.ready) else { return Ok(()) };
        if let Some(share) = self.share.as_ref().filter(|_| shown_in == Kind::TaskConsole) { share.publish_front(&panel, sequence, &front); }
        window.screen.as_mut().map_or(Ok(()), |screen| screen.pixels.submit(panel, sequence, front))
    }

    /// Each window keeps the mappings of its own panels in `kept`.
    pub fn retain_panels(&mut self, kept: &[String]) -> Result<(), String> {
        for window in self.open.iter_mut().filter(|window| window.ready) {
            let own: Vec<String> = kept.iter().filter(|panel| owner(panel) == window.kind).cloned().collect();
            if let Some(share) = self.share.as_ref().filter(|_| window.kind == Kind::TaskConsole) { share.retain(&own); }
            if let Some(screen) = &mut window.screen { screen.pixels.retain_panels(&own)?; }
        }
        Ok(())
    }
}

fn serve(root: &PathBuf, request: &wry::http::Request<Vec<u8>>) -> wry::http::Response<std::borrow::Cow<'static, [u8]>> {
    let relative = request.uri().path().trim_start_matches('/');
    let relative = if relative.is_empty() { "index.html" } else { relative };
    // The product mark the title bar wears, the window's and the taskbar's own file.
    if relative == "zlc.ico" && request.method() == "GET" {
        return wry::http::Response::builder().header("Content-Type", "image/x-icon").body(std::borrow::Cow::Borrowed(&include_bytes!("../assets/zlc.ico")[..])).unwrap();
    }
    match root.join(relative).canonicalize() {
        Ok(path) if path.starts_with(root) && path.is_file() && request.method() == "GET" => {
            let mime = match path.extension().and_then(|x| x.to_str()).unwrap_or("") {
                "html" => "text/html; charset=utf-8", "js" => "text/javascript; charset=utf-8",
                "css" => "text/css; charset=utf-8", "ttf" => "font/ttf", "woff2" => "font/woff2", "ico" => "image/x-icon",
                _ => "application/octet-stream",
            };
            match std::fs::read(path) {
                Ok(data) => wry::http::Response::builder().header("Content-Type", mime).header("Cache-Control", "no-cache").body(data.into()).unwrap(),
                Err(error) => wry::http::Response::builder().status(500).body(error.to_string().into_bytes().into()).unwrap(),
            }
        }
        _ => wry::http::Response::builder().status(404).body(b"Resource not found".to_vec().into()).unwrap(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A device's editor is named, parsed, titled and paged by its `control_window`: the SLM's as before,
    /// the addressing card's beside it; a name without a device is no window.
    #[test]
    fn device_editor_windows_are_named_by_their_control_window() {
        for (editor, window, title) in [(Editor::Slm, "slm-editor", "slm1 SLM Editor"), (Editor::Addressing, "addressing-editor", "slm1 Addressing Editor")] {
            let kind = Kind::Editor(editor, "slm1".into());
            assert_eq!(kind.key(), format!("{window}:slm1"));
            assert_eq!(Kind::parse(&kind.key()), Some(kind.clone()));
            assert_eq!(kind.title(), title);
            assert_eq!(kind.page(), format!("{window}&device=slm1"));
            assert!(kind.reads("devices") && !kind.reads("panels"));
            assert_eq!(Kind::parse(&format!("{window}:")), None);
            assert_eq!(Editor::of_notice(editor.notice()), Some(editor));
        }
        assert_eq!(Kind::parse("addressing-editor:card a").map(|kind| kind.page()), Some("addressing-editor&device=card%20a".into()));
        assert_eq!(Kind::parse("addressing-editorx:card"), None);
        assert_eq!(owner("slm-slm1-target"), Kind::Editor(Editor::Slm, "slm1".into()));
    }

    /// Input goes to a point review while one is open, and never to a window whose own file dialog is, whichever of the
    /// two ends first.
    #[test]
    fn a_window_takes_input_but_for_an_open_review_and_its_own_dialog() {
        use tao::platform::windows::EventLoopBuilderExtWindows;
        let events = tao::event_loop::EventLoopBuilder::<AppEvent>::with_user_event().with_any_thread(true).build();
        let setup = Setup { ui_root: PathBuf::new(), browser_args: String::new(), devtools: false, parked: None, headless: true };
        let mut windows = Windows::new(WebContext::new(None), setup, events.create_proxy());
        let (console, pulse, review) = (Kind::TaskConsole, Kind::PulseEditor, Kind::Review("calibration".into()));
        for kind in [&console, &pulse] { windows.make(kind, &events, true).unwrap(); }
        let input = |windows: &Windows| [&console, &pulse, &review].map(|kind| windows.takes_input(kind));
        assert_eq!(input(&windows), [true, true, true]);
        windows.dialogs.claim(&Some(pulse.clone())).unwrap();
        assert_eq!(input(&windows), [true, false, true]);
        windows.make(&review, &events, true).unwrap();
        assert_eq!(input(&windows), [false, false, true]);
        windows.close(&review);
        assert_eq!(input(&windows), [true, false, true]);
        windows.make(&review, &events, true).unwrap();
        windows.answered(Ask::new(Some(pulse.clone()), serde_json::json!({"id": 1, "action": "pulse_open"})), Ok(None));
        assert_eq!(input(&windows), [false, false, true]);
        windows.close(&review);
        assert_eq!(input(&windows), [true, true, true]);
    }
}
