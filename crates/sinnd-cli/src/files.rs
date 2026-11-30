//! Input and output files of the apps. The file name `-` stands for stdin when reading and for
//! stdout when writing.

use std::fmt;
use std::io::{Read, Write};

/// File name that stands for stdin or stdout.
pub const STDIO: &str = "-";

/// A failed read or write of a named file.
#[derive(Debug)]
pub struct IoError {
	/// File name as given on the command line (`-` for stdin or stdout).
	pub path: String,
	/// `true` if writing failed, `false` if reading failed.
	pub writing: bool,
	pub error: std::io::Error,
}

impl fmt::Display for IoError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let action = if self.writing { "cannot write" } else { "cannot read" };
		write!(f, "{action} {}: {}", display_name(&self.path, self.writing), self.error)
	}
}

impl std::error::Error for IoError {
	fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
		Some(&self.error)
	}
}

/// Returns the name of a file for messages: `<stdin>` or `<stdout>` for `-`, else the name.
///
/// @param[in] path - file name as given on the command line
/// @param[in] writing - `true` for an output file
pub fn display_name(path: &str, writing: bool) -> &str {
	match (path == STDIO, writing) {
		(true, false) => "<stdin>",
		(true, true) => "<stdout>",
		(false, _) => path,
	}
}

/// Reads a whole input file, or stdin for `-`.
///
/// @param[in] path - file name
pub fn read_input(path: &str) -> Result<Vec<u8>, IoError> {
	let result = if path == STDIO {
		let mut data = Vec::new();
		std::io::stdin().lock().read_to_end(&mut data).map(|_| data)
	} else {
		std::fs::read(path)
	};
	result.map_err(|error| IoError { path: path.to_owned(), writing: false, error })
}

/// Writes `data` as the whole content of an output file, or to stdout for `-`.
///
/// @param[in] path - file name
/// @param[in] data - content to write
pub fn write_output(path: &str, data: &[u8]) -> Result<(), IoError> {
	let result = if path == STDIO {
		let mut stdout = std::io::stdout().lock();
		stdout.write_all(data).and_then(|_| stdout.flush())
	} else {
		std::fs::write(path, data)
	};
	result.map_err(|error| IoError { path: path.to_owned(), writing: true, error })
}

#[cfg(test)]
mod tests {
	use super::*;

	fn temp_path(name: &str) -> std::path::PathBuf {
		std::env::temp_dir().join(format!("sinnd-cli-{}-{name}", std::process::id()))
	}

	#[test]
	fn write_then_read_round_trip() {
		let path = temp_path("round-trip.txt");
		let name = path.to_string_lossy().into_owned();
		write_output(&name, b"layer A\r\n").unwrap();
		assert_eq!(read_input(&name).unwrap(), b"layer A\r\n");
		std::fs::remove_file(&path).unwrap();
	}

	#[test]
	fn read_missing_file_fails() {
		let path = temp_path("missing.sinnd");
		let name = path.to_string_lossy().into_owned();
		let error = read_input(&name).unwrap_err();
		assert_eq!(error.path, name);
		assert!(!error.writing);
		assert!(error.to_string().starts_with(&format!("cannot read {name}: ")));
	}

	#[test]
	fn names_of_stdio() {
		assert_eq!(display_name("-", false), "<stdin>");
		assert_eq!(display_name("-", true), "<stdout>");
		assert_eq!(display_name("a.sinnd", true), "a.sinnd");
	}
}
