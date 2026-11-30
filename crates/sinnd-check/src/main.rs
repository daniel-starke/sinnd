//! Entry point of `sinnd-check`: wires the command line to the library of this crate.

#![forbid(unsafe_code)]

use sinnd::modules::SourceLoader;
use sinnd_check::{Host, run};
use sinnd_cli::{FileSystemLoader, IoError, read_input, write_output};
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
}

fn main() -> std::process::ExitCode {
	let mut host = FileSystem { loader: FileSystemLoader };
	let outcome = run(std::env::args().skip(1).collect(), &mut host);
	let mut stderr = std::io::stderr().lock();
	// there is no better place to report a failing stderr
	let _ = stderr.write_all(outcome.stderr.as_bytes()).and_then(|_| stderr.flush());
	outcome.exit.into()
}
