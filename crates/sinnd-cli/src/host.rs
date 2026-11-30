//! File access of an app run: `main.rs` gives the apps the file system, tests memory, so the logic
//! in each app's `lib.rs` runs without processes.

use crate::files::IoError;
use sinnd::modules::SourceLoader;

/// File access of a run.
pub trait Host {
	/// Reads a root file given on the command line, or stdin for `-`.
	fn read(&mut self, path: &str) -> Result<Vec<u8>, IoError>;
	/// Writes the whole output to a file, or to stdout for `-`.
	fn write(&mut self, path: &str, data: &[u8]) -> Result<(), IoError>;
	/// Reads imported files.
	fn loader(&mut self) -> &mut dyn SourceLoader;
}
