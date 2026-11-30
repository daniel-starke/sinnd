//! Printing of diagnostics to stderr in the form of `doc/sinnd-diagnostics.md`.

use sinnd::diag::{Diagnostics, render_all};
use sinnd::source::SourceMap;
use std::io::Write;

/// Prints all collected diagnostics to stderr. Write errors are ignored: there is no better place
/// to report them.
///
/// @param[in] map - source files the diagnostics point into
/// @param[in] diagnostics - diagnostics to print
pub fn print_diagnostics(map: &SourceMap, diagnostics: &Diagnostics) {
	let text = render_all(map, diagnostics);
	let mut stderr = std::io::stderr().lock();
	let _ = stderr.write_all(text.as_bytes()).and_then(|_| stderr.flush());
}
