//! Golden tests of the rendered diagnostics: every `tests/diagnostics/<code>.sinnd` must report
//! `<code>`, and its rendered diagnostics must equal `<code>.out`. Every diagnostic code has such a
//! file, here or, for the codes of the ONNX export, in `sinnd-onnx/tests/diagnostics`.
//! `SINND_BLESS=1` rewrites the `.out` files.
//!
//! Each file is loaded with its imports (spec §4), which are read relative to
//! `tests/diagnostics`; files only imported by a test live in a subdirectory. Like the apps, the
//! static semantics run only after an error-free load and the shape checks only after error-free
//! static semantics. A line
//! `# select: <name>` (or `# select:` alone) also selects the model, a line `# elaborate: <name>`
//! (or `# elaborate:` alone) also elaborates it after error-free shape checks, with the values of
//! the lines `# define: <name>=<value>` (like `-D`). A line `# chart: <name>` selects the layer
//! or model `<name>` for its definition view (like `sinnd-viz --layer`). A line `# rewrite:` also
//! collects the rewrite rules of the file after error-free shape checks (like `--rewrite`).

use sinnd::ast::Ident;
use sinnd::diag::{Code, Diagnostics, render_all};
use sinnd::elaborate::{Override, elaborate};
use sinnd::modules::{LoadError, SourceLoader, load_program};
use sinnd::parser::parse_expression;
use sinnd::rewrite::collect_rules;
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::{SourceMap, Span};
use std::path::{Path, PathBuf};

/// Loads imports from the test directory.
struct DirectoryLoader {
	directory: PathBuf,
}

impl SourceLoader for DirectoryLoader {
	fn load(&mut self, path: &str) -> Result<Vec<u8>, LoadError> {
		std::fs::read(self.directory.join(path)).map_err(|_| LoadError::NotFound)
	}
}

fn directory() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("diagnostics")
}

fn diagnostics_of(name: &str, bytes: Vec<u8>) -> (String, Vec<Code>) {
	let text = String::from_utf8_lossy(&bytes).into_owned();
	let directive = |prefix: &str| {
		text.lines().find_map(|line| line.strip_prefix(prefix).map(|name| name.trim().to_owned()))
	};
	let selection = directive("# select:");
	let elaboration = directive("# elaborate:");
	let chart = directive("# chart:");
	let rules = directive("# rewrite:");
	let defines: Vec<String> = text
		.lines()
		.filter_map(|line| line.strip_prefix("# define:").map(|d| d.trim().to_owned()))
		.collect();
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let mut loader = DirectoryLoader { directory: directory() };
	let program = load_program(name, bytes, &mut loader, &mut map, &mut diagnostics);
	// like the apps: syntax and import errors would give follow-up errors
	if !diagnostics.has_errors() {
		let semantics = check_program(&program, &mut diagnostics);
		if !diagnostics.has_errors() {
			check_shapes(&program, &semantics, &mut diagnostics);
		}
		if rules.is_some() && !diagnostics.has_errors() {
			collect_rules(&program, &[program.root()], &mut diagnostics);
		}
		if let Some(selection) = elaboration.filter(|_| !diagnostics.has_errors()) {
			let mut overrides = Vec::new();
			for define in &defines {
				let source = map.add("<-D>", define.as_str());
				let length = define.find('=').unwrap_or(define.len());
				let name =
					Ident { name: define[..length].to_owned(), span: Span::new(source, 0, length) };
				if let Some(value) =
					parse_expression(source, map.text(source), length + 1, &mut diagnostics)
				{
					overrides.push(Override { name, value });
				}
			}
			let name = Some(selection.as_str()).filter(|name| !name.is_empty());
			if let Some(model) = program.select_model(name, &mut diagnostics) {
				elaborate(&program, &semantics, model, &overrides, &mut diagnostics);
			}
		}
	}
	if let Some(selection) = selection {
		let name = Some(selection.as_str()).filter(|name| !name.is_empty());
		program.select_model(name, &mut diagnostics);
	}
	if let Some(chart) = chart {
		program.select_definition(&chart, &mut diagnostics);
	}
	let codes = diagnostics.items().iter().map(|d| d.code).collect();
	(render_all(&map, &diagnostics), codes)
}

fn inputs() -> Vec<PathBuf> {
	let mut inputs: Vec<_> = std::fs::read_dir(directory())
		.unwrap()
		.map(|entry| entry.unwrap().path())
		.filter(|path| path.extension().is_some_and(|e| e == "sinnd"))
		.collect();
	inputs.sort();
	inputs
}

#[test]
fn rendered_diagnostics_match_golden_files() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let mut failures = Vec::new();
	for input in inputs() {
		let name = input.file_name().unwrap().to_string_lossy().into_owned();
		let code = name.trim_end_matches(".sinnd");
		let (rendered, codes) = diagnostics_of(&name, std::fs::read(&input).unwrap());
		assert!(
			codes.iter().any(|c| c.to_string() == code),
			"{name} does not report {code}: {codes:?}"
		);
		let golden = input.with_extension("out");
		if bless {
			std::fs::write(&golden, &rendered).unwrap();
			continue;
		}
		let expected = std::fs::read_to_string(&golden).unwrap_or_default().replace("\r\n", "\n");
		if rendered != expected {
			failures.push(format!("{name}:\n--- expected\n{expected}--- got\n{rendered}"));
		}
	}
	assert!(
		failures.is_empty(),
		"golden mismatch (SINND_BLESS=1 rewrites):\n{}",
		failures.join("\n")
	);
}

/// The codes of the ONNX export and import are tested by `sinnd-onnx` in its `tests/diagnostics`
/// (`.sinnd` exports, `.onnx` imports).
fn export_inputs() -> Vec<String> {
	let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sinnd-onnx/tests/diagnostics");
	std::fs::read_dir(directory)
		.map(|entries| {
			entries
				.filter_map(|entry| entry.ok().map(|entry| entry.path()))
				.filter(|path| path.extension().is_some_and(|e| e == "sinnd" || e == "onnx"))
				.map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
				.collect()
		})
		.unwrap_or_default()
}

#[test]
fn every_code_has_a_golden_test() {
	let mut names: Vec<_> = inputs()
		.iter()
		.map(|path| path.file_stem().unwrap().to_string_lossy().into_owned())
		.collect();
	names.extend(export_inputs());
	// an imported text that fails the checks is an importer bug: `sinnd-onnx/tests/import.rs`
	// triggers it with an invalid text
	names.push("E0113".to_owned());
	for code in Code::ALL {
		assert!(names.contains(&code.to_string()), "no tests/diagnostics/{code}.sinnd");
	}
}
