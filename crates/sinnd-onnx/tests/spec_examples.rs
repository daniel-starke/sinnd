//! Export of the spec examples (interop §2–§4): every model of the complete-file
//! ```` ```sinnd ```` blocks of `doc/sinnd-spec.md` and `doc/sinnd-interop.md` exports to ONNX
//! with the default options; `tests/spec/<model>.dump` holds its rendered diagnostics (warnings)
//! and its text dump. `SINND_BLESS=1` rewrites the dumps.
//!
//! `cargo xtask verify-onnx` checks the same models with `onnx.checker` and onnxruntime.

use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::modules::{MemoryLoader, load_program};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd_onnx::export::{ExportOptions, export};
use sinnd_onnx::onnx::dump_model;
use std::path::{Path, PathBuf};

fn directory() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("spec")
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

#[test]
fn spec_examples_export() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let mut failures = Vec::new();
	let mut exported = 0;
	for (name, code) in complete_blocks() {
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let bytes = code.into_bytes();
		let program =
			load_program(&name, bytes, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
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
		for model in models {
			let mut diagnostics = Diagnostics::new();
			let graph =
				elaborate(&program, &semantics, model, &[], &mut diagnostics).expect("a graph");
			let mut exported_diagnostics = Diagnostics::new();
			let options = ExportOptions::default();
			let onnx =
				export(&program, &semantics, &graph, &mut map, &options, &mut exported_diagnostics)
					.map(|exported| exported.model);
			let rendered = render_all(&map, &exported_diagnostics);
			let Some(onnx) = onnx else {
				failures.push(format!("{name}: {} does not export:\n{rendered}", graph.name));
				continue;
			};
			exported += 1;
			let actual = format!("{rendered}{}", dump_model(&onnx));
			let golden = directory().join(format!("{}.dump", graph.name));
			if bless {
				std::fs::create_dir_all(directory()).unwrap();
				std::fs::write(&golden, &actual).unwrap();
				continue;
			}
			let expected =
				std::fs::read_to_string(&golden).unwrap_or_default().replace("\r\n", "\n");
			if actual != expected {
				failures.push(format!("{name}: {} differs from {}", graph.name, golden.display()));
			}
		}
	}
	assert!(exported >= 4, "the spec has at least four example models");
	assert!(failures.is_empty(), "(SINND_BLESS=1 rewrites)\n{}", failures.join("\n"));
}
