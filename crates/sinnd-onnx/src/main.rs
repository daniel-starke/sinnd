//! Entry point of `sinnd-onnx`: wires the command line to the library of this crate.

#![forbid(unsafe_code)]

use sinnd::modules::SourceLoader;
use sinnd_cli::files::read_input_range;
use sinnd_cli::{FileSystemLoader, Host, IoError, read_input, write_output};
use sinnd_onnx::run;
use std::io::Write;

/// The file system and stdin/stdout.
struct FileSystem {
	loader: FileSystemLoader,
}

impl Host for FileSystem {
	fn read(&mut self, path: &str) -> Result<Vec<u8>, IoError> {
		read_input(path)
	}

	fn write(&mut self, path: &str, data: &[u8]) -> Result<(), IoError> {
		write_output(path, data)
	}

	fn loader(&mut self) -> &mut dyn SourceLoader {
		&mut self.loader
	}

	fn read_range(&mut self, path: &str, offset: u64, length: u64) -> Result<Vec<u8>, IoError> {
		read_input_range(path, offset, length)
	}
}

fn main() -> std::process::ExitCode {
	let mut host = FileSystem { loader: FileSystemLoader };
	let outcome = run(std::env::args().skip(1).collect(), &mut host);
	let mut stderr = std::io::stderr().lock();
	// there is no better place to report a failing stderr
	let _ = stderr.write_all(outcome.stderr.as_bytes()).and_then(|_| stderr.flush());
	outcome.exit.into()
}
