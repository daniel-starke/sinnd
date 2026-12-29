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
	/// Reads `length` bytes from `offset` of a file (ONNX external data); a file that ends before
	/// is an error. The default reads the whole file with [`Host::read`].
	fn read_range(&mut self, path: &str, offset: u64, length: u64) -> Result<Vec<u8>, IoError> {
		let data = self.read(path)?;
		crate::files::byte_range(&data, offset, length)
			.map(<[u8]>::to_vec)
			.ok_or_else(|| crate::files::short_file(path, data.len() as u64, offset, length))
	}
}
