//! ONNX import (interop §5): every model of `tests/export/*.sinnd` and of the complete-file blocks
//! of the spec documents is exported with the default options, imported (without and with
//! `--raise`) and checked through the pipeline (interop §5.4). `tests/import/<file>.out` holds
//! the imported texts with their diagnostics. `SINND_BLESS=1` rewrites them.

use sinnd::ast::DefinitionKind;
use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::graph::NodeKind;
use sinnd::modules::{MemoryLoader, ModuleKey, StdModule, load_program};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd_onnx::compare::structural_differences;
use sinnd_onnx::export::{DimNames, ExportOptions, Weights, export};
use sinnd_onnx::import::ImportOptions;
use sinnd_onnx::import_model;
use sinnd_onnx::onnx::{decode_model, encode_model};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

fn tests() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("tests")
}

/// Exports every model of `text`; returns the model names and encoded models.
fn export_models(name: &str, text: &str) -> Vec<(String, Vec<u8>)> {
	export_with(name, text, &ExportOptions::default())
}

/// The export options of a line `# options: ...` (the export subset of the command line).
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

fn export_with(name: &str, text: &str, options: &ExportOptions) -> Vec<(String, Vec<u8>)> {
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
	let mut out = Vec::new();
	for model in models {
		let mut diagnostics = Diagnostics::new();
		let graph = elaborate(&program, &semantics, model, &[], &mut diagnostics).expect("a graph");
		let onnx = export(&program, &semantics, &graph, &mut map, options, &mut diagnostics)
			.unwrap_or_else(|| panic!("{name}: {}", render_all(&map, &diagnostics)));
		out.push((graph.name.clone(), encode_model(&onnx)));
	}
	out
}

/// Imports a model; returns the text (or nothing) and the rendered diagnostics.
fn import(name: &str, bytes: &[u8], options: &ImportOptions) -> (Option<String>, String) {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let file = format!("{name}.onnx");
	let text = import_model(&file, bytes, options, &mut map, &mut diagnostics);
	(text, render_all(&map, &diagnostics))
}

fn imported_all(name: &str, text: &str) -> (String, Vec<String>) {
	let mut out = String::new();
	let mut failures = Vec::new();
	let mut exports = export_models(name, text);
	// exports with the options of the file (functions, lower opsets)
	if let Some(line) = text.lines().find_map(|line| line.strip_prefix("# options:")) {
		for (model, bytes) in export_with(name, text, &options_of(line)) {
			exports.push((format!("{model} (options:{line})"), bytes));
		}
	}
	for (model, bytes) in exports {
		for (label, options) in [
			("import", ImportOptions::default()),
			("import --raise", ImportOptions { raise: true }),
		] {
			let (imported, rendered) = import(&model, &bytes, &options);
			out.push_str(&format!("##### {model}: {label}\n{rendered}"));
			match imported {
				Some(text) => out.push_str(&text),
				None => failures.push(format!("{name}/{model} ({label}):\n{rendered}")),
			}
		}
	}
	(out, failures)
}

fn check_golden(golden: &Path, actual: &str, bless: bool, mismatches: &mut Vec<String>) {
	if bless {
		std::fs::write(golden, actual).unwrap();
		return;
	}
	let expected = std::fs::read_to_string(golden).unwrap_or_default().replace("\r\n", "\n");
	if actual != expected {
		mismatches.push(golden.display().to_string());
	}
}

/// interop §5.4: exported models import to SiNND that passes the checks
#[test]
fn exported_models_import_5_4() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let mut inputs: Vec<PathBuf> = std::fs::read_dir(tests().join("export"))
		.unwrap()
		.map(|entry| entry.unwrap().path())
		.filter(|path| path.extension().is_some_and(|e| e == "sinnd"))
		.collect();
	inputs.sort();
	let mut failures = Vec::new();
	let mut mismatches = Vec::new();
	for input in inputs {
		let name = input.file_name().unwrap().to_string_lossy().into_owned();
		let text = std::fs::read_to_string(&input).unwrap().replace("\r\n", "\n");
		let (out, mut failed) = imported_all(&name, &text);
		failures.append(&mut failed);
		check_golden(
			&tests().join("import").join(name.replace(".sinnd", ".out")),
			&out,
			bless,
			&mut mismatches,
		);
	}
	assert!(failures.is_empty(), "imports failed:\n{}", failures.join("\n"));
	assert!(mismatches.is_empty(), "golden mismatch (SINND_BLESS=1 rewrites): {mismatches:?}");
}

/// The complete-file blocks of both documents.
fn complete_blocks() -> Vec<(String, String)> {
	let documents = [
		("sinnd-spec.md", include_str!("../../../doc/sinnd-spec.md")),
		("sinnd-interop.md", include_str!("../../../doc/sinnd-interop.md")),
	];
	let mut blocks = Vec::new();
	for (document, text) in documents {
		let text = text.replace("\r\n", "\n");
		let mut lines = text.lines().enumerate();
		while let Some((index, line)) = lines.next() {
			if line != "```sinnd" {
				continue;
			}
			let mut code = String::new();
			for (_, line) in lines.by_ref() {
				if line.starts_with("```") {
					break;
				}
				code.push_str(line);
				code.push('\n');
			}
			blocks.push((format!("{document}:{}", index + 1), code));
		}
	}
	blocks
}

/// interop §5.4: the spec examples import after their export
#[test]
fn spec_examples_import_5_4() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let mut failures = Vec::new();
	let mut mismatches = Vec::new();
	for (name, code) in complete_blocks() {
		for (model, bytes) in export_models(&name, &code) {
			let mut out = String::new();
			for (label, options) in [
				("import", ImportOptions::default()),
				("import --raise", ImportOptions { raise: true }),
			] {
				let (imported, rendered) = import(&model, &bytes, &options);
				out.push_str(&format!("##### {label}\n{rendered}"));
				match imported {
					Some(text) => out.push_str(&text),
					None => failures.push(format!("{name}/{model} ({label}):\n{rendered}")),
				}
			}
			let golden = tests().join("import").join(format!("spec-{model}.out"));
			check_golden(&golden, &out, bless, &mut mismatches);
		}
	}
	assert!(failures.is_empty(), "imports failed:\n{}", failures.join("\n"));
	assert!(mismatches.is_empty(), "golden mismatch (SINND_BLESS=1 rewrites): {mismatches:?}");
}

/// The graph input and initializer names of a model, sorted.
fn weight_names(bytes: &[u8]) -> Vec<String> {
	let model = sinnd_onnx::onnx::decode_model(bytes).expect("a model");
	let graph = model.graph.expect("a graph");
	let mut names: Vec<String> = graph.input.iter().map(|i| i.name.clone()).collect();
	names.extend(graph.initializer.iter().map(|t| t.name.clone()));
	names.sort();
	names
}

/// interop §3.5, §3.6: `@onnx_name` gives the re-exported import the names of the original
#[test]
fn reexported_imports_keep_onnx_names_3_6() {
	let mut failures = Vec::new();
	let mut sources: Vec<(String, String)> = complete_blocks();
	for entry in std::fs::read_dir(tests().join("export")).unwrap() {
		let path = entry.unwrap().path();
		if path.extension().is_some_and(|e| e == "sinnd") {
			let text = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
			sources.push((path.display().to_string(), text));
		}
	}
	for (name, code) in sources {
		for (model, bytes) in export_models(&name, &code) {
			let (Some(text), _) = import(&model, &bytes, &ImportOptions::default()) else {
				continue;
			};
			let again = export_models(&format!("{model}.sinnd"), &text);
			let Some((_, reexported)) = again.first() else { continue };
			if weight_names(&bytes) != weight_names(reexported) {
				failures.push(format!(
					"{model}: {:?} became {:?}",
					weight_names(&bytes),
					weight_names(reexported)
				));
			}
		}
	}
	assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// interop §5.4: the export of an import equals the export of the original up to node and inner
/// value names, for every model with the default options and those of its file, imported with and
/// without `--raise`
#[test]
fn round_trips_are_structurally_equal_5_4() {
	let mut sources: Vec<(String, String)> = complete_blocks();
	let mut files: Vec<PathBuf> = std::fs::read_dir(tests().join("export"))
		.unwrap()
		.map(|entry| entry.unwrap().path())
		.filter(|path| path.extension().is_some_and(|e| e == "sinnd"))
		.collect();
	files.sort();
	for path in files {
		let text = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
		sources.push((path.file_name().unwrap().to_string_lossy().into_owned(), text));
	}
	let mut failures = Vec::new();
	let mut checked = 0;
	for (name, code) in sources {
		let mut configurations = vec![("default".to_owned(), ExportOptions::default())];
		if let Some(line) = code.lines().find_map(|line| line.strip_prefix("# options:")) {
			configurations.push((line.trim().to_owned(), options_of(line)));
		}
		for (label, options) in configurations {
			for (model, bytes) in export_with(&name, &code, &options) {
				let original = decode_model(&bytes).expect("a model");
				for raise in [false, true] {
					let text = match import(&model, &bytes, &ImportOptions { raise }) {
						(Some(text), _) => text,
						(None, rendered) => {
							failures.push(format!("{name}/{model} ({label}): {rendered}"));
							continue;
						}
					};
					let again = export_with(&format!("{model}.sinnd"), &text, &options);
					let Some((_, reexported)) = again.first() else {
						failures.push(format!("{name}/{model} ({label}): no model imported"));
						continue;
					};
					let reexported = decode_model(reexported).expect("a model");
					let differences = structural_differences(&original, &reexported);
					checked += 1;
					if !differences.is_empty() {
						let differences = differences.join("\n  ");
						failures.push(format!(
							"{name}/{model} ({label}, raise {raise}):\n  {differences}"
						));
					}
				}
			}
		}
	}
	assert!(checked > 50, "only {checked} round trips");
	let count = failures.len();
	assert!(failures.is_empty(), "{count} round trips differ:\n{}", failures.join("\n"));
}

/// The std definitions that the elaborated models of `text` call.
fn called_std_definitions(name: &str, text: &str, called: &mut BTreeSet<String>) {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let bytes = text.as_bytes().to_vec();
	let program = load_program(name, bytes, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
	let semantics = check_program(&program, &mut diagnostics);
	check_shapes(&program, &semantics, &mut diagnostics);
	for id in program.definition_ids().filter(|id| id.module == program.root()) {
		if program.definition(id).is_none_or(|d| d.kind != DefinitionKind::Model) {
			continue;
		}
		let Some(graph) = elaborate(&program, &semantics, id, &[], &mut diagnostics) else {
			continue;
		};
		for node in &graph.nodes {
			let definition = match &node.kind {
				NodeKind::Op { definition, .. } | NodeKind::Layer { definition, .. } => *definition,
				_ => continue,
			};
			let is_std = program
				.module(definition.module)
				.is_some_and(|module| matches!(module.key, ModuleKey::Std(_)));
			if let (true, Some(found)) = (is_std, program.definition(definition)) {
				called.insert(found.name.name.clone());
			}
		}
	}
}

/// interop §5.4: the round-trip models call every public op and layer of `std.core` and `std.nn`
#[test]
fn round_trips_cover_the_std_library_5_4() {
	let mut called = BTreeSet::new();
	for (name, code) in complete_blocks() {
		called_std_definitions(&name, &code, &mut called);
	}
	for entry in std::fs::read_dir(tests().join("export")).unwrap() {
		let path = entry.unwrap().path();
		if path.extension().is_some_and(|e| e == "sinnd") {
			let text = std::fs::read_to_string(&path).unwrap().replace("\r\n", "\n");
			called_std_definitions(&path.display().to_string(), &text, &mut called);
		}
	}
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let text = b"import std.nn
"
	.to_vec();
	let program =
		load_program("std.sinnd", text, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
	let mut missing = Vec::new();
	let mut checked = 0;
	for module in program.modules() {
		let ModuleKey::Std(std_module @ (StdModule::Core | StdModule::Nn)) = module.key else {
			continue;
		};
		for definition in &module.parsed.file.definitions {
			let name = &definition.name.name;
			checked += 1;
			if !name.starts_with('_') && !called.contains(name) {
				missing.push(format!("{}.{name}", std_module.name()));
			}
		}
	}
	assert!(checked > 80, "only {checked} std definitions");
	assert!(missing.is_empty(), "no round-trip model calls {missing:?}");
}

/// interop §5.4: an imported text that does not pass the checks is an importer bug (E0113)
#[test]
fn invalid_imported_text_is_reported() {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let text = "model M(x: [2, 4]) -> (y) {\n    y = x * x\n}\n";
	let passed = sinnd_onnx::validate_import("M.sinnd", text, &mut map, &mut diagnostics);
	assert!(!passed);
	let rendered = render_all(&map, &diagnostics);
	assert!(rendered.contains("error[E0113]"), "{rendered}");
}
