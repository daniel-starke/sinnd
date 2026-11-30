//! Golden tests of `sinnd-check`: every `tests/cli/<case>.args` holds the arguments of one run, one
//! per line, and `<case>.out` the expected exit code, stdout, stderr and written files. Files are
//! read relative to `tests/cli`, stdin (`-`) from `<case>.stdin`. `SINND_BLESS=1` rewrites the
//! `.out` files.

use sinnd::modules::{LoadError, SourceLoader};
use sinnd_check::{Host, run};
use sinnd_cli::IoError;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn directory() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("cli")
}

struct DirectoryLoader {
	directory: PathBuf,
}

impl SourceLoader for DirectoryLoader {
	fn load(&mut self, path: &str) -> Result<Vec<u8>, LoadError> {
		std::fs::read(self.directory.join(path)).map_err(|_| LoadError::NotFound)
	}
}

/// Reads from the test directory, collects everything written.
struct TestHost {
	loader: DirectoryLoader,
	stdin: Vec<u8>,
	written: BTreeMap<String, Vec<u8>>,
}

impl Host for TestHost {
	fn read(&mut self, path: &str) -> Result<Vec<u8>, IoError> {
		if path == "-" {
			return Ok(std::mem::take(&mut self.stdin));
		}
		std::fs::read(self.loader.directory.join(path)).map_err(|_| IoError {
			path: path.to_owned(),
			writing: false,
			// a fixed message: the text of the OS error differs between platforms
			error: std::io::Error::new(std::io::ErrorKind::NotFound, "file not found"),
		})
	}

	fn write(&mut self, path: &str, data: &[u8]) -> Result<(), IoError> {
		if path.starts_with("readonly/") {
			let error =
				std::io::Error::new(std::io::ErrorKind::PermissionDenied, "permission denied");
			return Err(IoError { path: path.to_owned(), writing: true, error });
		}
		self.written.entry(path.to_owned()).or_default().extend_from_slice(data);
		Ok(())
	}

	fn loader(&mut self) -> &mut dyn SourceLoader {
		&mut self.loader
	}
}

fn run_case(args_file: &Path) -> String {
	let text = std::fs::read_to_string(args_file).unwrap().replace("\r\n", "\n");
	let args: Vec<String> = text.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
	let stdin = std::fs::read(args_file.with_extension("stdin")).unwrap_or_default();
	let mut host = TestHost {
		loader: DirectoryLoader { directory: directory() },
		stdin,
		written: BTreeMap::new(),
	};
	let outcome = run(args, &mut host);
	let mut out = format!("exit: {}\n", outcome.exit.code());
	let stdout = host.written.remove("-").unwrap_or_default();
	out.push_str("--- stdout\n");
	out.push_str(&String::from_utf8_lossy(&stdout));
	out.push_str("--- stderr\n");
	out.push_str(&outcome.stderr);
	for (path, data) in &host.written {
		out.push_str(&format!("--- file {path}\n"));
		out.push_str(&String::from_utf8_lossy(data));
	}
	out
}

#[test]
fn golden_runs() {
	let bless = std::env::var_os("SINND_BLESS").is_some();
	let mut cases: Vec<PathBuf> = std::fs::read_dir(directory())
		.unwrap()
		.map(|entry| entry.unwrap().path())
		.filter(|path| path.extension().is_some_and(|ext| ext == "args"))
		.collect();
	cases.sort();
	assert!(!cases.is_empty());
	let mut failures = Vec::new();
	for case in &cases {
		let actual = run_case(case);
		let expected_file = case.with_extension("out");
		if bless {
			std::fs::write(&expected_file, &actual).unwrap();
			continue;
		}
		let expected =
			std::fs::read_to_string(&expected_file).unwrap_or_default().replace("\r\n", "\n");
		if actual != expected {
			failures.push(format!("{}:\n{actual}", case.display()));
		}
	}
	assert!(failures.is_empty(), "{}", failures.join("\n"));
}
