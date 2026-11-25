//! Named minimal scenes for the unit tests of every crate (spec `11_atom_scene.md` §6; compiled with the tests or
//! the `testing` feature only). Their parameters are written here; no external file is read.
//!
//! The names: `two-level-rest` (two levels at rest), `travelling` (one travelling beam), `standing-1d` (a 1D
//! standing wave), `tweezer-beam` (the tweezer and one beam), `six-beam-3d` (three dimensions, six beams), and the
//! angled variants `<name>~tilt<degrees>` and `<name>~ellip<degrees>`.

use crate::request::Request;

/// The minimal scene of a name (above) as a request. Precondition: a listed name. Guarantee: the request passes
/// `Request::validate`. Work: none counted. Panics on an unknown name.
pub fn scene(name: &str) -> Request {
    todo!()
}
