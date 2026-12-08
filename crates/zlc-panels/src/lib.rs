//! What a program needs to show Runtime data in plot panels of a WebView window, whichever
//! program it is (the lab desktop, the Atom Workbench): the panels' bindings to signals and
//! the reads they take (`panels`), a read as the Figure document sees it (`read`), an image's
//! live point layer (`overlay`), the finished pixels' way into the page (`pixels`), a state
//! message as the change since the last (`delta`), and opt-in timing evidence (`trace`).
//! The program's own event loop decides when a document is executed and what it accepts.
pub mod delta;
pub mod overlay;
pub mod panels;
pub mod pixels;
pub mod read;
pub mod service;
pub mod trace;
#[cfg(any(test, feature = "fixtures"))]
pub mod fixtures;
