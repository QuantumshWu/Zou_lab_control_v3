//! The window shell of a program whose pages live in WebView2 windows (the lab desktop, the
//! Atom Workbench): the frameless window's frame and caption (`frame`), its icon and placing
//! (`chrome`), the finished plot pixels' shared-memory way into the page (`pixels`), a state
//! message as the change since the last (`delta`), opt-in timing evidence of that way
//! (`trace`) and the operator's file dialogs, owned by a window (`dialog`). What is drawn and
//! from which data is `zlc_plot::host`'s.
pub mod chrome;
pub mod delta;
pub mod dialog;
pub mod frame;
pub mod pixels;
pub mod trace;
