//! Golden tests of `sinnd-viz`: every `tests/cli/<case>.args` holds the arguments of one run, one
//! per line, and `<case>.out` the expected exit code, stdout, stderr and written files. Files are
//! read relative to `tests/cli`, stdin (`-`) from `<case>.stdin`. `SINND_BLESS=1` rewrites the
//! golden files.
//!
//! The renderer has its own golden SVGs, so an SVG shows here only with its first lines (size,
//! title, theme, embedded font) and its line count. A PNG shows its size; its pixels are compared
//! with `<case>.png` with a small tolerance for rasterizer differences between platforms. Cases
//! named `png_*` need the feature `png`.

use sinnd::modules::{LoadError, SourceLoader};
use sinnd_cli::IoError;
use sinnd_viz::{Host, run};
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

const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";
/// Lines of an SVG shown in the golden output, and their longest shown length.
const SVG_LINES: usize = 4;
const SVG_LINE_LENGTH: usize = 120;

/// The golden form of a written file.
fn describe(data: &[u8]) -> String {
	if data.starts_with(PNG_SIGNATURE) {
		return match png_size(data) {
			Some((width, height)) => format!("PNG {width} × {height}\n"),
			None => "PNG without header\n".to_owned(),
		};
	}
	let text = String::from_utf8_lossy(data);
	if !text.starts_with("<svg ") {
		return text.into_owned();
	}
	let mut out = String::new();
	for line in text.lines().take(SVG_LINES) {
		let mut shown: String = line.chars().take(SVG_LINE_LENGTH).collect();
		if shown.len() < line.len() {
			shown.push('…');
		}
		out.push_str(&shown);
		out.push('\n');
	}
	out.push_str(&format!("… ({} lines)\n", text.lines().count()));
	out
}

/// Width and height from the `IHDR` chunk.
fn png_size(data: &[u8]) -> Option<(u32, u32)> {
	let header = data.get(16..24)?;
	let width = u32::from_be_bytes(header[..4].try_into().ok()?);
	let height = u32::from_be_bytes(header[4..].try_into().ok()?);
	Some((width, height))
}

/// Runs a case; returns the golden text and the written PNGs.
fn run_case(args_file: &Path) -> (String, Vec<Vec<u8>>) {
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
	let stdout = host.written.remove("-");
	out.push_str("--- stdout\n");
	if let Some(stdout) = &stdout {
		out.push_str(&describe(stdout));
	}
	out.push_str("--- stderr\n");
	out.push_str(&outcome.stderr);
	for (path, data) in &host.written {
		out.push_str(&format!("--- file {path}\n"));
		out.push_str(&describe(data));
	}
	let pngs = stdout
		.into_iter()
		.chain(host.written.into_values())
		.filter(|data| data.starts_with(PNG_SIGNATURE))
		.collect();
	(out, pngs)
}

#[test]
fn golden_runs() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let mut cases: Vec<PathBuf> = std::fs::read_dir(directory())
		.unwrap()
		.map(|entry| entry.unwrap().path())
		.filter(|path| path.extension().is_some_and(|ext| ext == "args"))
		.filter(|path| {
			cfg!(feature = "png")
				|| !path.file_name().is_some_and(|name| name.to_string_lossy().starts_with("png_"))
		})
		.collect();
	cases.sort();
	assert!(!cases.is_empty());
	let mut failures = Vec::new();
	for case in &cases {
		let (actual, pngs) = run_case(case);
		let expected_file = case.with_extension("out");
		assert!(pngs.len() <= 1, "{}: one PNG per case", case.display());
		if bless {
			std::fs::write(&expected_file, &actual).unwrap();
			if let Some(png) = pngs.first() {
				std::fs::write(case.with_extension("png"), png).unwrap();
			}
			continue;
		}
		let expected =
			std::fs::read_to_string(&expected_file).unwrap_or_default().replace("\r\n", "\n");
		if actual != expected {
			failures.push(format!("{}:\n{actual}", case.display()));
		}
		#[cfg(feature = "png")]
		if let Some(png) = pngs.first()
			&& let Err(message) = pixels::compare(png, &case.with_extension("png"))
		{
			failures.push(format!("{}: {message}", case.display()));
		}
	}
	assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[cfg(feature = "png")]
mod pixels {
	use resvg::tiny_skia::Pixmap;
	use std::path::Path;

	/// A channel differing by more than this counts as a different pixel.
	const CHANNEL_TOLERANCE: u8 = 16;
	/// Largest share of different pixels, in parts per million.
	const DIFFERENT_PIXELS_PPM: usize = 1000;

	/// Compares a PNG with the golden PNG `golden`.
	pub fn compare(png: &[u8], golden: &Path) -> Result<(), String> {
		let actual = Pixmap::decode_png(png).map_err(|error| error.to_string())?;
		let data =
			std::fs::read(golden).map_err(|error| format!("{}: {error}", golden.display()))?;
		let expected = Pixmap::decode_png(&data).map_err(|error| error.to_string())?;
		let size = |pixmap: &Pixmap| (pixmap.width(), pixmap.height());
		if size(&actual) != size(&expected) {
			return Err(format!("size {:?} instead of {:?}", size(&actual), size(&expected)));
		}
		let different = actual
			.data()
			.chunks(4)
			.zip(expected.data().chunks(4))
			.filter(|(a, e)| {
				a.iter().zip(e.iter()).any(|(a, e)| a.abs_diff(*e) > CHANNEL_TOLERANCE)
			})
			.count();
		let total = actual.data().len() / 4;
		if different * 1_000_000 > total * DIFFERENT_PIXELS_PPM {
			return Err(format!("{different} of {total} pixels differ from {}", golden.display()));
		}
		Ok(())
	}
}
