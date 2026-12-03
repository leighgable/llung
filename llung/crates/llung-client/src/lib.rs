//! llung-client: the headless app core extracted from `tui::App`.
//!
//! Frontends (TUI, CLI, FFI) embed [`ClientCore`], drive it from their
//! own event loop, and render the [`ClientEvent`]s it emits. No
//! terminal or UI dependencies here — that is the whole point of B1
//! (see B1-CLIENT-EXTRACTION.md).

pub mod commands;
pub mod paths;
pub mod spawn;
pub mod util;
