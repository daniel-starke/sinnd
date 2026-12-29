//! Checks of the embedded standard library (`std/`): every file parses without diagnostics and is
//! formatted canonically, the modules define every name of spec Appendix B, and every
//! decomposition in `std/decomp/` matches the op it replaces (interop §4.4).
//!
//! All std files pass the static checks and the shape checks without diagnostics.

use sinnd::ast::dump::dump;
use sinnd::ast::{Arg, Block, Definition, DefinitionKind, Else, File, Stmt, StmtKind};
use sinnd::diag::{Diagnostics, render_all};
use sinnd::format::{FormatSource, format};
use sinnd::modules::{
	MemoryLoader, STD_DECOMPOSITIONS, StdModule, load_decomposition, load_program,
};
use sinnd::parser::parse;
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use std::collections::BTreeMap;

/// Every std file as (file name, source).
fn std_files() -> Vec<(&'static str, &'static str)> {
	let modules = StdModule::ALL.iter().map(|module| (module.file_name(), module.source()));
	let decompositions = STD_DECOMPOSITIONS.iter().map(|file| (file.file_name, file.source));
	modules.chain(decompositions).collect()
}

/// Parses `source`; panics with the rendered diagnostics if there are any.
fn parse_clean(file_name: &str, source: &str) -> File {
	let mut map = SourceMap::new();
	let id = map.add(file_name, source);
	let mut diagnostics = Diagnostics::new();
	let parsed = parse(id, map.text(id), &mut diagnostics);
	assert!(
		!diagnostics.has_errors() && diagnostics.warning_count() == 0,
		"{}",
		render_all(&map, &diagnostics)
	);
	let formatted =
		format(&parsed.file, Some(FormatSource { text: source, comments: &parsed.comments }));
	let source = source.replace("\r\n", "\n");
	let first_difference = formatted.lines().zip(source.lines()).position(|(a, b)| a != b);
	assert!(
		formatted == source,
		"{file_name} is not formatted canonically; first differing line {:?}: {:?}",
		first_difference.map(|index| index + 1),
		first_difference.and_then(|index| formatted.lines().nth(index)),
	);
	parsed.file
}

#[test]
fn std_files_parse_and_are_canonical() {
	for (file_name, source) in std_files() {
		parse_clean(file_name, source);
	}
}

/// spec §4: decomposition files may import `std.nn` (qualified); loading and checking them
/// reports nothing, also not that they shadow `std.core` ops (interop §4.4).
#[test]
fn decomposition_files_load_and_check() {
	for file in STD_DECOMPOSITIONS {
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_decomposition(file, &mut map, &mut diagnostics);
		let semantics = check_program(&program, &mut diagnostics);
		if !diagnostics.has_errors() {
			check_shapes(&program, &semantics, &mut diagnostics);
		}
		let clean = !diagnostics.has_errors() && diagnostics.warning_count() == 0;
		assert!(clean, "{}", render_all(&map, &diagnostics));
	}
}

/// std.core and std.nn pass the static checks without diagnostics.
#[test]
fn std_modules_check() {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let root = b"import std.nn
"
	.to_vec();
	let program =
		load_program("root.sinnd", root, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
	let semantics = check_program(&program, &mut diagnostics);
	if !diagnostics.has_errors() {
		check_shapes(&program, &semantics, &mut diagnostics);
	}
	let clean = !diagnostics.has_errors() && diagnostics.warning_count() == 0;
	assert!(clean, "{}", render_all(&map, &diagnostics));
}

/// The definitions of a std module by name.
fn definitions(module: StdModule) -> BTreeMap<String, Definition> {
	let file = parse_clean(module.file_name(), module.source());
	file.definitions
		.into_iter()
		.map(|definition| (definition.name.name.clone(), definition))
		.collect()
}

/// Dump of the signature alone: kind, name, inputs, hyper-parameters and outputs.
fn signature_dump(definition: &Definition) -> String {
	let mut definition = definition.clone();
	definition.kind = DefinitionKind::Op;
	definition.annotations.clear();
	definition.body = None;
	dump(&File { imports: Vec::new(), definitions: vec![definition] })
}

/// Collects the `param`/`state` declarations of `block`, including those in static branches.
fn collect_params(block: &Block, params: &mut Vec<Stmt>) {
	for stmt in &block.stmts {
		match &stmt.kind {
			StmtKind::Param { .. } => {
				let mut stmt = stmt.clone();
				stmt.annotations.clear();
				params.push(stmt);
			}
			StmtKind::If(conditional) => {
				let mut conditional = Some(conditional);
				while let Some(current) = conditional {
					collect_params(&current.then_body, params);
					conditional = match &current.else_branch {
						Some(Else::Block(block)) => {
							collect_params(block, params);
							None
						}
						Some(Else::Chain(chained)) => Some(chained),
						None => None,
					};
				}
			}
			_ => {}
		}
	}
}

/// Dump of the `param`/`state` declarations of a definition in declaration order.
fn params_dump(definition: &Definition) -> String {
	let mut params = Vec::new();
	if let Some(body) = &definition.body {
		collect_params(body, &mut params);
	}
	let mut holder = definition.clone();
	holder.kind = DefinitionKind::Op;
	holder.annotations.clear();
	holder.body = Some(Block { stmts: params, span: definition.span });
	dump(&File { imports: Vec::new(), definitions: vec![holder] })
}

/// The `@onnx` annotation of a definition and whether it is decomposed for some configurations: it
/// names a minimum opset (`version=`) or has an `@onnx_decompose_if`.
fn onnx_mapping(definition: &Definition) -> Option<bool> {
	let annotation =
		definition.annotations.iter().find(|annotation| annotation.name.name == "onnx")?;
	let versioned = annotation.args.as_ref().is_some_and(|args| {
		args.items
			.iter()
			.any(|arg| matches!(arg, Arg::Named { name, .. } if name.name == "version"))
	});
	let conditional =
		definition.annotations.iter().any(|annotation| annotation.name.name == "onnx_decompose_if");
	Some(versioned || conditional)
}

/// interop §4.4: a decomposition has the signature and the `param`/`state`s of the op it replaces
/// (so member paths agree, interop §3.6); every op that ONNX cannot map directly, only from a
/// given opset on or not for all hyper-parameters (`@onnx_decompose_if`), has one.
#[test]
fn decompositions_match_their_ops_4_4() {
	let mut ops = BTreeMap::new();
	for module in StdModule::ALL {
		for (name, definition) in definitions(*module) {
			ops.insert(name, definition);
		}
	}
	let mut decomposed = Vec::new();
	for file in STD_DECOMPOSITIONS {
		let parsed = parse_clean(file.file_name, file.source);
		for layer in &parsed.definitions {
			let name = &layer.name.name;
			assert_eq!(layer.kind, DefinitionKind::Layer, "{name}: decompositions are layers");
			let op = ops.get(name).unwrap_or_else(|| panic!("{name}: no std op of that name"));
			assert_eq!(op.kind, DefinitionKind::Op, "{name}: only ops are decomposed");
			assert_eq!(signature_dump(layer), signature_dump(op), "{name}: signature differs");
			assert_eq!(params_dump(layer), params_dump(op), "{name}: params differ");
			decomposed.push(name.clone());
		}
	}
	for (name, op) in &ops {
		if op.kind != DefinitionKind::Op {
			continue;
		}
		let needs_decomposition = onnx_mapping(op).is_none_or(|versioned| versioned);
		assert_eq!(
			needs_decomposition,
			decomposed.contains(name),
			"{name}: an op needs a decomposition exactly if it has no `@onnx`, a `version` or an `@onnx_decompose_if`"
		);
	}
}

/// The names of spec Appendix B per module: the backtick spans of the bullets below
/// `**`std.core`**` and `**`std.nn`**`.
fn appendix_b_names() -> BTreeMap<&'static str, Vec<String>> {
	let spec = include_str!("../../../doc/sinnd-spec.md").replace("\r\n", "\n");
	let appendix = spec
		.split("## Appendix B.")
		.nth(1)
		.and_then(|rest| rest.split("## Appendix C.").next())
		.expect("spec has an Appendix B");
	let mut names: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
	let mut module = None;
	let mut bullet = String::new();
	let mut flush = |module: Option<&'static str>, bullet: &mut String| {
		if let Some(module) = module {
			for (index, part) in bullet.split('`').enumerate() {
				if index % 2 == 1 {
					names
						.entry(module)
						.or_default()
						.extend(part.split_whitespace().map(str::to_owned));
				}
			}
		}
		bullet.clear();
	};
	for line in appendix.lines() {
		if line.starts_with("- ") {
			flush(module, &mut bullet);
			bullet.push_str(line);
		} else if line.starts_with("  ") {
			bullet.push(' ');
			bullet.push_str(line.trim());
		} else {
			flush(module, &mut bullet);
			if line.starts_with("**`std.core`**") {
				module = Some("std.core");
			} else if line.starts_with("**`std.nn`**") {
				module = Some("std.nn");
			}
		}
	}
	flush(module, &mut bullet);
	names
}

/// spec App. B: the std modules define every listed name.
#[test]
fn modules_define_appendix_b_names() {
	let listed = appendix_b_names();
	for module in StdModule::ALL {
		let defined = definitions(*module);
		let names =
			listed.get(module.name()).unwrap_or_else(|| panic!("no list for {}", module.name()));
		assert!(names.len() > 10, "{}: Appendix B list not found", module.name());
		for name in names {
			assert!(
				defined.contains_key(name),
				"{}: `{name}` of Appendix B is not defined",
				module.name()
			);
		}
	}
}

/// spec §14: every std definition has a docstring as its first statement.
#[test]
fn std_definitions_have_docstrings_14() {
	for (file_name, source) in std_files() {
		for definition in parse_clean(file_name, source).definitions {
			let first = definition.body.as_ref().and_then(|body| body.stmts.first());
			let documented = first.is_some_and(|stmt| matches!(stmt.kind, StmtKind::Doc(_)));
			assert!(documented, "{file_name}: `{}` has no docstring", definition.name.name);
		}
	}
}
