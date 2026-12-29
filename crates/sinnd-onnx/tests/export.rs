//! Golden tests of the ONNX export (interop §2–§4): every model of `tests/export/<file>.sinnd` is
//! exported with the default options; `<file>.dump` holds the text dumps of all of them. A line
//! `# options: <args>` of the file adds a second export of every model with those command-line
//! options (`--opset 18`, `--functions`, ...), dumped after the first. Exports must give no
//! warnings, and every encoded model decodes again to the same message. `SINND_BLESS=1` rewrites
//! the dumps.
//!
//! The same models are checked with `onnx.checker` and onnxruntime by `cargo xtask verify-onnx`.

use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::modules::{MemoryLoader, load_program};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd_onnx::export::{DimNames, ExportOptions, Weights, export};
use sinnd_onnx::onnx::{decode_model, dump_model, encode_model};
use std::path::{Path, PathBuf};

fn directory() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("export")
}

/// The export options of a `# options:` line (the export subset of the command line).
fn options_of(line: &str) -> ExportOptions {
	let mut options = ExportOptions::default();
	let mut words = line.split_whitespace();
	while let Some(word) = words.next() {
		match word {
			"--opset" => {
				options.opset = words.next().and_then(|w| w.parse().ok()).expect("an opset")
			}
			"--functions" => options.functions = true,
			"--drop-dropout" => options.drop_dropout = true,
			"--dim-names" => {
				assert_eq!(words.next(), Some("generated"));
				options.dim_names = DimNames::Generated;
			}
			"--weights" => {
				options.weights = match words.next() {
					Some("zeros") => Weights::Zeros,
					Some("random") => Weights::Random,
					_ => Weights::Inputs,
				}
			}
			other => panic!("unknown option {other}"),
		}
	}
	options
}

/// Exports every model of `text` with `options`; returns the dumps.
fn export_all(name: &str, text: &str, options: &ExportOptions) -> String {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let bytes = text.as_bytes().to_vec();
	let program = load_program(name, bytes, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
	let semantics = check_program(&program, &mut diagnostics);
	check_shapes(&program, &semantics, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "{}", render_all(&map, &diagnostics));
	let models: Vec<_> = program
		.definition_ids()
		.filter(|&id| id.module == program.root())
		.filter(|&id| {
			program.definition(id).is_some_and(|d| d.kind == sinnd::ast::DefinitionKind::Model)
		})
		.collect();
	let mut out = String::new();
	for model in models {
		let mut diagnostics = Diagnostics::new();
		let graph = elaborate(&program, &semantics, model, &[], &mut diagnostics).expect("a graph");
		let onnx = export(&program, &semantics, &graph, &mut map, options, &mut diagnostics)
			.map(|exported| exported.model);
		assert!(diagnostics.items().is_empty(), "{name}:\n{}", render_all(&map, &diagnostics));
		let onnx = onnx.expect("a model");
		let bytes = encode_model(&onnx);
		assert_eq!(decode_model(&bytes).expect("decodes"), onnx, "{name}: the model round-trips");
		out.push_str(&format!("=== {}\n", graph.name));
		out.push_str(&dump_model(&onnx));
	}
	out
}

#[test]
fn exports_match_golden_dumps() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let mut inputs: Vec<PathBuf> = std::fs::read_dir(directory())
		.unwrap()
		.map(|entry| entry.unwrap().path())
		.filter(|path| path.extension().is_some_and(|e| e == "sinnd"))
		.collect();
	inputs.sort();
	let mut failures = Vec::new();
	for input in inputs {
		let name = input.file_name().unwrap().to_string_lossy().into_owned();
		let text = std::fs::read_to_string(&input).unwrap().replace("\r\n", "\n");
		let mut dumped = export_all(&name, &text, &ExportOptions::default());
		if let Some(line) = text.lines().find_map(|line| line.strip_prefix("# options:")) {
			dumped.push_str(&format!("\n##### options:{line}\n"));
			dumped.push_str(&export_all(&name, &text, &options_of(line)));
		}
		let golden = input.with_extension("dump");
		if bless {
			std::fs::write(&golden, &dumped).unwrap();
			continue;
		}
		let expected = std::fs::read_to_string(&golden).unwrap_or_default().replace("\r\n", "\n");
		if dumped != expected {
			failures.push(name);
		}
	}
	assert!(failures.is_empty(), "golden mismatch (SINND_BLESS=1 rewrites): {failures:?}");
}

/// interop §3.3: shape inference reads no `value_info` in functions, so reshapes there copy the
/// symbolic dims with 0; elsewhere the values of `Attention` get a `value_info`
#[test]
fn attention_values_have_known_dims_3_3() {
	let text = "import std.nn

layer SplitAttention(x: [N, T, 16]) -> (y: [N, T, 16]) {
    let (heads, width) = (4, 4)
    k = Reshape(Reshape(x, [N, T, 2, 8]), [N, T, 16])
    v = Rearrange(x, [N, T, (heads, width)], [N, heads, T, width])
    v = Rearrange(v, [N, heads, T, width], [N, T, (heads, width)])
    y = ScaledDotProductAttention(x, k, v, heads=heads)
}

model Calls(x: [N, T, 16]) -> (y: [N, T, 16]) {
    y = SplitAttention(x)
}
";
	let inlined = export_all("calls.sinnd", text, &ExportOptions::default());
	assert!(inlined.contains("value_info Calls/SplitAttention/v#2: float[N, T, 16]"), "{inlined}");
	let options = ExportOptions { functions: true, ..ExportOptions::default() };
	let called = export_all("calls.sinnd", text, &options);
	for shape in ["{0, 0, 2, 8}", "{0, 0, 4, 4}", "{0, 0, 16}"] {
		assert!(called.contains(shape), "{shape}:\n{called}");
	}
	assert!(!called.contains("Concat"), "{called}");
}
