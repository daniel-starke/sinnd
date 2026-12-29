//! Conformance test over the model sheets of the knowledge base `kb/*.md` (`doc/model-sheet.md`).
//!
//! - The front matter has the required keys in template order, a known `field` and a valid
//!   `sinnd` fidelity; `kb/README.md` links every sheet.
//! - Every sheet has exactly one ```` ```sinnd ```` block. It is a complete file: it parses, is
//!   formatted canonically, loads its imports, passes the static and shape checks and elaborates
//!   every model it defines, all without errors or warnings.
//! - Model names are unique across the kb; the graph dump of each model equals
//!   `tests/kb/<model>.graph` (`SINND_BLESS=1` rewrites it). A dump above 1 MiB is stored as one
//!   line with its FNV-1a hash, byte count and line count instead of the text; `sinnd-check --dump
//!   graph` on the block prints the dump itself.
//!
//! The sheets are checked on all cores; the golden files are compared and written afterwards in
//! the order of the sheets, so the failures are the same on every run.

use sinnd::ast::DefinitionKind;
use sinnd::ast::dump::dump;
use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::format::{FormatSource, format};
use sinnd::graph::dump::dump as dump_graph;
use sinnd::modules::{DefinitionId, MemoryLoader, load_program};
use sinnd::parser::parse;
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd_testing::map_on_all_cores;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// Front matter keys in template order, with whether they are required.
const FRONT_MATTER_KEYS: [(&str, bool); 13] = [
	("name", true),
	("aliases", false),
	("authors", true),
	("organization", false),
	("published", true),
	("venue", false),
	("field", true),
	("fields", false),
	("tags", true),
	("parameters", true),
	("compute", false),
	("license", false),
	("sinnd", true),
];

const FIELDS: [&str; 24] = [
	"fundamental",
	"vision/classification",
	"vision/detection",
	"vision/segmentation",
	"vision/dense",
	"vision/3d",
	"vision/video",
	"vision/restoration",
	"vision/self-supervised",
	"generative/image",
	"generative/video",
	"language",
	"language/embedding",
	"sequence",
	"speech",
	"audio",
	"multimodal",
	"graph",
	"reinforcement-learning",
	"robotics",
	"recommendation",
	"tabular",
	"time-series",
	"science",
];

const FIDELITIES: [&str; 3] = ["faithful", "simplified", "sketch"];

/// Longest graph dump that is stored as text.
const MAX_GOLDEN_TEXT_BYTES: usize = 1 << 20;

struct Sheet {
	slug: String,
	text: String,
}

impl Sheet {
	fn file(&self) -> String {
		format!("kb/{}.md", self.slug)
	}
}

/// The outcome of the checks of one sheet that need no other sheet.
#[derive(Default)]
struct CheckedSheet {
	failures: Vec<String>,
	/// The models of the block in source order with the content of their golden files.
	models: Vec<(String, String)>,
}

fn kb_directory() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("../../kb")
}

/// Every sheet of `kb/` except the index, sorted by slug.
fn sheets() -> Vec<Sheet> {
	let mut sheets = Vec::new();
	for entry in std::fs::read_dir(kb_directory()).expect("kb directory") {
		let path = entry.expect("kb entry").path();
		let Some(slug) = path.file_stem().and_then(|stem| stem.to_str()) else { continue };
		if path.extension().is_none_or(|extension| extension != "md") || slug == "README" {
			continue;
		}
		let text = std::fs::read_to_string(&path).expect("sheet").replace("\r\n", "\n");
		sheets.push(Sheet { slug: slug.to_owned(), text });
	}
	sheets.sort_by(|a, b| a.slug.cmp(&b.slug));
	sheets
}

/// The top-level keys and values of the YAML front matter, in order.
fn front_matter(text: &str) -> Result<Vec<(String, String)>, String> {
	let mut lines = text.lines();
	if lines.next() != Some("---") {
		return Err("no front matter".to_owned());
	}
	let mut keys = Vec::new();
	for line in lines {
		if line == "---" {
			return Ok(keys);
		}
		if line.starts_with(' ') || line.is_empty() {
			continue;
		}
		let Some((key, value)) = line.split_once(':') else {
			return Err(format!("front matter line `{line}` has no key"));
		};
		keys.push((key.to_owned(), value.trim().to_owned()));
	}
	Err("front matter is not closed".to_owned())
}

fn check_front_matter(text: &str) -> Vec<String> {
	let keys = match front_matter(text) {
		Ok(keys) => keys,
		Err(error) => return vec![error],
	};
	let mut problems = Vec::new();
	let mut order = Vec::new();
	for (key, _) in &keys {
		match FRONT_MATTER_KEYS.iter().position(|(known, _)| known == key) {
			Some(position) => order.push(position),
			None => problems.push(format!("unknown front matter key `{key}`")),
		}
	}
	if order.windows(2).any(|pair| pair[0] >= pair[1]) {
		problems.push("front matter keys are not in template order".to_owned());
	}
	for (key, required) in FRONT_MATTER_KEYS {
		if required && !keys.iter().any(|(present, _)| present == key) {
			problems.push(format!("front matter misses `{key}`"));
		}
	}
	let value = |key: &str| keys.iter().find(|(present, _)| present == key).map(|(_, v)| v);
	if let Some(field) = value("field")
		&& !FIELDS.contains(&field.as_str())
	{
		problems.push(format!("unknown field `{field}`"));
	}
	if let Some(fidelity) = value("sinnd")
		&& !FIDELITIES.contains(&fidelity.as_str())
	{
		problems.push(format!("unknown fidelity `{fidelity}`"));
	}
	problems
}

/// The code of the ```` ```sinnd ```` blocks of `text` with their 1-based line numbers.
fn sinnd_blocks(text: &str) -> Result<Vec<(usize, String)>, String> {
	let mut blocks = Vec::new();
	let mut lines = text.lines().enumerate();
	while let Some((index, line)) = lines.next() {
		let Some(info) = line.strip_prefix("```sinnd") else { continue };
		if !info.trim().is_empty() {
			return Err(format!("line {}: sheet blocks are complete files (```sinnd)", index + 1));
		}
		let mut code = String::new();
		for (_, line) in lines.by_ref() {
			if line.starts_with("```") {
				break;
			}
			code.push_str(line);
			code.push('\n');
		}
		blocks.push((index + 1, code));
	}
	Ok(blocks)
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

fn check_canonical(name: &str, code: &str) -> Result<(), String> {
	let (ast, formatted) = parse_and_format(name, code)?;
	let (reparsed, _) = parse_and_format(name, &formatted)
		.map_err(|errors| format!("formatted text does not parse:\n{errors}\n{formatted}"))?;
	if reparsed != ast {
		return Err(format!("formatting changed the AST:\n{formatted}"));
	}
	if formatted != code {
		return Err(format!("block is not formatted canonically:\n{formatted}"));
	}
	Ok(())
}

/// 64-bit FNV-1a, which is stable across Rust versions unlike the hashers of `std`.
fn fnv1a(bytes: &[u8]) -> u64 {
	bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
		(hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
	})
}

/// The content of the golden file of a graph dump: the dump, or its hash if it is too large.
fn golden_content(dump: String) -> String {
	if dump.len() <= MAX_GOLDEN_TEXT_BYTES {
		return dump;
	}
	let hash = fnv1a(dump.as_bytes());
	format!("fnv1a {hash:016x}, {} bytes, {} lines\n", dump.len(), dump.lines().count())
}

/// Loads, checks and elaborates every model of `code` in source order; returns the model names
/// with the content of their golden files.
fn elaborate_block(name: &str, code: &str) -> Result<Vec<(String, String)>, String> {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let content = code.as_bytes().to_vec();
	let program = load_program(name, content, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
	let semantics = check_program(&program, &mut diagnostics);
	if !diagnostics.has_errors() {
		check_shapes(&program, &semantics, &mut diagnostics);
	}
	let root = program.root();
	let count = program.module(root).map_or(0, |module| module.parsed.file.definitions.len());
	let models: Vec<_> = (0..count)
		.map(|index| DefinitionId { module: root, index })
		.filter(|&id| program.definition(id).is_some_and(|d| d.kind == DefinitionKind::Model))
		.collect();
	let mut graphs = Vec::new();
	if models.is_empty() {
		// Reports that the block defines no model.
		program.select_model(None, &mut diagnostics);
	}
	if !diagnostics.has_errors() {
		for model in models {
			if let Some(graph) = elaborate(&program, &semantics, model, &[], &mut diagnostics) {
				let golden = golden_content(dump_graph(&graph, &program));
				graphs.push((graph.name.clone(), golden));
			}
		}
	}
	if diagnostics.has_errors() || diagnostics.warning_count() > 0 || graphs.is_empty() {
		return Err(format!(
			"does not check and elaborate cleanly:\n{}",
			render_all(&map, &diagnostics)
		));
	}
	Ok(graphs)
}

/// Checks everything of a sheet that needs neither the other sheets nor the golden files.
fn check_sheet(sheet: &Sheet, index: &str) -> CheckedSheet {
	let file = sheet.file();
	let mut checked = CheckedSheet::default();
	for problem in check_front_matter(&sheet.text) {
		checked.failures.push(format!("{file}: {problem}"));
	}
	if !index.contains(&format!("]({}.md)", sheet.slug)) {
		checked.failures.push(format!("{file}: not linked from kb/README.md"));
	}
	let blocks = match sinnd_blocks(&sheet.text) {
		Ok(blocks) => blocks,
		Err(error) => {
			checked.failures.push(format!("{file}: {error}"));
			return checked;
		}
	};
	let [(line, code)] = blocks.as_slice() else {
		checked.failures.push(format!("{file}: has {} sinnd blocks instead of one", blocks.len()));
		return checked;
	};
	let result = check_canonical(&format!("{file}:{line}"), code)
		.and_then(|()| elaborate_block(&format!("{}.sinnd", sheet.slug), code));
	match result {
		Ok(models) => checked.models = models,
		Err(error) => checked.failures.push(format!("{file}:{line}: {error}")),
	}
	checked
}

#[test]
fn golden_files_of_large_dumps_hold_a_hash() {
	// Test vectors of the FNV reference (64-bit FNV-1a).
	assert_eq!(fnv1a(b""), 0xcbf2_9ce4_8422_2325);
	assert_eq!(fnv1a(b"foobar"), 0x8594_4171_f739_67e8);
	let largest_text = "x\n".repeat(MAX_GOLDEN_TEXT_BYTES / 2);
	assert_eq!(golden_content(largest_text.clone()), largest_text);
	let hashed = golden_content(largest_text + "y\n");
	assert!(hashed.starts_with("fnv1a "), "{hashed}");
	assert!(hashed.ends_with(", 1048578 bytes, 524289 lines\n"), "{hashed}");
}

/// doc/model-sheet.md: every sheet follows the template and its block is a clean complete file.
#[test]
fn kb_sheets_check_and_elaborate_to_golden_graphs() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let golden_directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("kb");
	let index = std::fs::read_to_string(kb_directory().join("README.md")).expect("kb index");
	let sheets = sheets();
	assert!(!sheets.is_empty(), "no sheets in kb/");
	let checked_sheets = map_on_all_cores(&sheets, |sheet| check_sheet(sheet, &index));
	let mut failures = Vec::new();
	let mut models: BTreeMap<String, String> = BTreeMap::new();
	for (sheet, checked) in sheets.iter().zip(checked_sheets) {
		let file = sheet.file();
		failures.extend(checked.failures);
		for (model, content) in checked.models {
			if let Some(other) = models.insert(model.clone(), file.clone()) {
				failures.push(format!("{file}: model `{model}` is also defined in {other}"));
				continue;
			}
			let golden = golden_directory.join(format!("{model}.graph"));
			if bless {
				std::fs::create_dir_all(&golden_directory).unwrap();
				std::fs::write(&golden, &content).unwrap();
				continue;
			}
			let expected =
				std::fs::read_to_string(&golden).unwrap_or_default().replace("\r\n", "\n");
			if content != expected {
				failures.push(format!(
					"{file}: graph differs from {} (SINND_BLESS=1 rewrites; `sinnd-check --dump \
					 graph -m {model} <file>` with the block of the sheet shows it)",
					golden.display()
				));
			}
		}
	}
	for entry in std::fs::read_dir(&golden_directory).into_iter().flatten().flatten() {
		let path = entry.path();
		let stem = path.file_stem().and_then(|stem| stem.to_str()).unwrap_or_default();
		if !models.contains_key(stem) {
			failures.push(format!("{}: no kb model of this name", path.display()));
		}
	}
	assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}
