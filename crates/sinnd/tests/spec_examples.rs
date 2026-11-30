//! Conformance test over the ```` ```sinnd ```` code blocks of `doc/sinnd-spec.md` and
//! `doc/sinnd-interop.md`. The info string says what a block is:
//!
//! - ```` ```sinnd ````: a complete file; it must parse, load its imports and pass the static
//!   checks and the shape checks without errors. A file with a model must elaborate; its graph
//!   dump equals `tests/graphs/<model>.graph` (`SINND_BLESS=1` rewrites it).
//! - ```` ```sinnd syntax ````: a complete file that only has to parse, e.g. because it imports
//!   files or uses layers that do not exist.
//! - ```` ```sinnd fragment ````: statements; they are parsed inside a dummy layer.
//! - ```` ```sinnd partial ````: elided with `...` or not statements; only lexed.
//!
//! Every parsed block must also survive formatting: the formatted text parses to the same AST,
//! and formatting it again changes nothing.

use sinnd::ast::dump::dump;
use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::format::{FormatSource, format};
use sinnd::graph::dump::dump as dump_graph;
use sinnd::lexer::lex;
use sinnd::modules::{MemoryLoader, load_program};
use sinnd::parser::parse;
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
	Complete,
	Syntax,
	Fragment,
	Partial,
}

struct Block {
	document: &'static str,
	line: usize,
	kind: Kind,
	code: String,
}

fn blocks() -> Vec<Block> {
	let documents = [
		("doc/sinnd-spec.md", include_str!("../../../doc/sinnd-spec.md")),
		("doc/sinnd-interop.md", include_str!("../../../doc/sinnd-interop.md")),
	];
	let mut blocks = Vec::new();
	for (document, text) in documents {
		let text = text.replace("\r\n", "\n");
		let mut lines = text.lines().enumerate();
		while let Some((index, line)) = lines.next() {
			let Some(info) = line.strip_prefix("```sinnd") else { continue };
			let kind = match info.trim() {
				"" => Kind::Complete,
				"syntax" => Kind::Syntax,
				"fragment" => Kind::Fragment,
				"partial" => Kind::Partial,
				other => panic!("{document}:{}: unknown block kind `{other}`", index + 1),
			};
			let mut code = String::new();
			for (_, line) in lines.by_ref() {
				if line.starts_with("```") {
					break;
				}
				code.push_str(line);
				code.push('\n');
			}
			blocks.push(Block { document, line: index + 1, kind, code });
		}
	}
	blocks
}

/// Parses `text` and returns its dump and its formatted text, or the rendered diagnostics.
fn parse_and_format(name: &str, text: &str) -> Result<(String, String), String> {
	let mut map = SourceMap::new();
	let id = map.add(name, text);
	let mut diagnostics = Diagnostics::new();
	let parsed = parse(id, map.text(id), &mut diagnostics);
	if diagnostics.has_errors() || diagnostics.warning_count() > 0 {
		return Err(render_all(&map, &diagnostics));
	}
	let source = FormatSource { text: map.text(id), comments: &parsed.comments };
	Ok((dump(&parsed.file), format(&parsed.file, Some(source))))
}

fn check_round_trip(name: &str, text: &str) -> Result<String, String> {
	let (ast, formatted) = parse_and_format(name, text)?;
	let (reparsed, reformatted) = parse_and_format(name, &formatted)
		.map_err(|errors| format!("formatted text does not parse:\n{errors}\n{formatted}"))?;
	if reparsed != ast {
		return Err(format!("formatting changed the AST:\n{formatted}"));
	}
	if reformatted != formatted {
		return Err(format!("formatting is not idempotent:\n{formatted}\n---\n{reformatted}"));
	}
	Ok(formatted)
}

#[test]
fn spec_code_blocks_parse_and_format() {
	let blocks = blocks();
	assert!(blocks.len() > 30, "only {} blocks found", blocks.len());
	let mut failures = Vec::new();
	for block in &blocks {
		let name = format!("{}:{}", block.document, block.line);
		let result = match block.kind {
			Kind::Complete | Kind::Syntax => {
				check_round_trip(&name, &block.code).map(|formatted| {
					if formatted != block.code {
						failures.push(format!(
							"{name}: block is not formatted canonically:\n{formatted}"
						));
					}
				})
			}
			Kind::Fragment => {
				let indented: String = block.code.lines().map(indent_line).collect();
				let wrapped = format!("layer Fragment(x) -> y {{\n{indented}}}\n");
				check_round_trip(&name, &wrapped).map(|formatted| {
					if formatted != wrapped {
						failures.push(format!(
							"{name}: block is not formatted canonically:\n{formatted}"
						));
					}
				})
			}
			Kind::Partial => {
				let mut map = SourceMap::new();
				let id = map.add(name.as_str(), block.code.as_str());
				let mut diagnostics = Diagnostics::new();
				lex(id, map.text(id), &mut diagnostics);
				if diagnostics.has_errors() { Err(render_all(&map, &diagnostics)) } else { Ok(()) }
			}
		};
		if let Err(error) = result {
			failures.push(format!("{name}: {error}"));
		}
	}
	assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

fn indent_line(line: &str) -> String {
	if line.is_empty() { "\n".to_owned() } else { format!("    {line}\n") }
}

/// spec §4: complete files import only the standard library, which must provide every module and
/// selected name they use; they pass the static checks.
#[test]
fn complete_spec_files_load_and_check() {
	let mut failures = Vec::new();
	for block in blocks().iter().filter(|block| block.kind == Kind::Complete) {
		let name = format!("{}:{}", block.document, block.line);
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let content = block.code.as_bytes().to_vec();
		let program =
			load_program(&name, content, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
		let semantics = check_program(&program, &mut diagnostics);
		if !diagnostics.has_errors() {
			check_shapes(&program, &semantics, &mut diagnostics);
		}
		if diagnostics.has_errors() {
			failures.push(render_all(&map, &diagnostics));
		}
	}
	assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The elaborated graph of every complete file with a model (spec §2), with its warnings as
/// comment lines, by model name.
fn elaborated_models() -> Vec<(String, String)> {
	let mut graphs = Vec::new();
	for block in blocks().iter().filter(|block| block.kind == Kind::Complete) {
		let Some(model) = block.code.lines().find_map(|line| line.strip_prefix("model ")) else {
			continue;
		};
		// named after the model, so that golden files do not change with the lines of the spec
		let model: String =
			model.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
		let name = format!("{model}.sinnd");
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let content = block.code.as_bytes().to_vec();
		let program =
			load_program(&name, content, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
		let semantics = check_program(&program, &mut diagnostics);
		check_shapes(&program, &semantics, &mut diagnostics);
		let model = program.select_model(None, &mut diagnostics).expect("one model");
		let graph = elaborate(&program, &semantics, model, &[], &mut diagnostics);
		let rendered = render_all(&map, &diagnostics);
		let graph = graph.unwrap_or_else(|| panic!("{name} does not elaborate:\n{rendered}"));
		let mut text = String::new();
		for line in rendered.lines() {
			text.push_str(format!("# {line}").trim_end());
			text.push('\n');
		}
		text.push_str(&dump_graph(&graph, &program));
		graphs.push((graph.name.clone(), text));
	}
	graphs
}

/// spec §15.1: the graphs of the spec models are golden files.
#[test]
fn spec_models_elaborate_to_golden_graphs() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("graphs");
	let mut failures = Vec::new();
	let graphs = elaborated_models();
	assert!(graphs.len() >= 4, "only {} models found", graphs.len());
	for (model, text) in graphs {
		let golden = directory.join(format!("{model}.graph"));
		if bless {
			std::fs::create_dir_all(&directory).unwrap();
			std::fs::write(&golden, &text).unwrap();
			continue;
		}
		let expected = std::fs::read_to_string(&golden).unwrap_or_default().replace("\r\n", "\n");
		if text != expected {
			failures.push(format!("{model}: graph differs from {}", golden.display()));
		}
	}
	assert!(
		failures.is_empty(),
		"golden mismatch (SINND_BLESS=1 rewrites):\n{}",
		failures.join("\n")
	);
}

/// The ids of spec §15.1 and the member paths of interop §3.6 exist in the spec models.
#[test]
fn spec_ids_and_member_paths_exist() {
	let graphs = elaborated_models();
	let text = |model: &str| {
		graphs.iter().find(|(name, _)| name == model).map(|(_, text)| text.clone()).unwrap()
	};
	for (model, needle) in [
		("ResNet18", " ResNet18/Stem/x#2 "),
		("ResNet18", "ResNet18/Stem/Conv2d/weight"),
		("ResNet18", "param Stem/Conv2d.weight "),
		("Encoder", " Encoder/for[3]/Block/x#2 "),
		("GPT", "GPT/embed/weight"),
		("GPT", "param embed.weight "),
		("GPT", "param pos "),
	] {
		assert!(text(model).contains(needle), "{model} has no `{needle}`");
	}
}
