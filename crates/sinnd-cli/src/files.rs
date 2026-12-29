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

/// Reads `length` bytes from `offset` of a file (ONNX external data); stdin and a file that ends
/// before are errors.
///
/// @param[in] path - file name
/// @param[in] offset - first byte
/// @param[in] length - number of bytes
pub fn read_input_range(path: &str, offset: u64, length: u64) -> Result<Vec<u8>, IoError> {
	use std::io::{Seek, SeekFrom};
	let error = |error| IoError { path: path.to_owned(), writing: false, error };
	if path == STDIO {
		return Err(error(std::io::Error::new(
			std::io::ErrorKind::Unsupported,
			"a range cannot be read from stdin",
		)));
	}
	let mut file = std::fs::File::open(path).map_err(error)?;
	let size = file.metadata().map_err(error)?.len();
	if offset.checked_add(length).is_none_or(|end| end > size) {
		return Err(short_file(path, size, offset, length));
	}
	file.seek(SeekFrom::Start(offset)).map_err(error)?;
	let mut data = Vec::new();
	file.take(length).read_to_end(&mut data).map_err(error)?;
	if data.len() as u64 != length {
		return Err(short_file(path, offset + data.len() as u64, offset, length));
	}
	Ok(data)
}

/// The bytes `offset .. offset + length` of `data`; `None` if `data` ends before.
pub fn byte_range(data: &[u8], offset: u64, length: u64) -> Option<&[u8]> {
	let start = usize::try_from(offset).ok()?;
	let end = start.checked_add(usize::try_from(length).ok()?)?;
	data.get(start..end)
}

/// The error of a range read beyond the end of a file of `size` bytes.
pub fn short_file(path: &str, size: u64, offset: u64, length: u64) -> IoError {
	IoError {
		path: path.to_owned(),
		writing: false,
		error: std::io::Error::new(
			std::io::ErrorKind::UnexpectedEof,
			format!("the file has {size} bytes, {length} bytes from byte {offset} were requested"),
		),
	}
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
	fn reads_ranges_within_the_file() {
		let path = temp_path("range.bin");
		let name = path.to_string_lossy().into_owned();
		write_output(&name, b"0123456789").unwrap();
		assert_eq!(read_input_range(&name, 2, 3).unwrap(), b"234");
		assert_eq!(read_input_range(&name, 10, 0).unwrap(), b"");
		let error = read_input_range(&name, 8, 3).unwrap_err();
		assert_eq!(error.error.kind(), std::io::ErrorKind::UnexpectedEof);
		assert!(read_input_range(&name, u64::MAX, 2).is_err());
		assert!(read_input_range(STDIO, 0, 1).is_err());
		std::fs::remove_file(&path).unwrap();
		assert_eq!(byte_range(b"abc", 1, 2), Some(&b"bc"[..]));
		assert_eq!(byte_range(b"abc", 2, 2), None);
		assert_eq!(byte_range(b"abc", u64::MAX, 1), None);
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
