//! Text dump of the [definition views](super::DefinitionView) of a module: per definition a header
//! line with its kind and name, then its tensor bindings (`id: shape`) and the definitions its
//! calls and operators apply (`<source text> -> Callee`), in source order. The format is stable;
//! `sinnd-check --dump definition` and golden tests use it.
//!
//! ```text
//! layer L
//!   x: [N, D]
//!   w: [D, out]
//!   y: [N, out]
//!   x * w -> MatMul
//! ```

use super::{DefinitionView, definition_view};
use crate::ast::DefinitionKind;
use crate::modules::{DefinitionId, ModuleId, Program};
use crate::semantics::Semantics;
use crate::sort::sort_by_key;
use crate::source::{SourceMap, Span};
use std::fmt::Write;

/// How much a definition dump shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default)]
pub enum Detail {
	/// Layers and models with their tensor bindings.
	Brief,
	/// Layers and models with their tensor bindings and callees.
	#[default]
	Normal,
	/// Like [`Detail::Normal`], ops included.
	Full,
}

impl Detail {
	/// Parses the name of a detail level (`brief`, `normal`, `full`).
	///
	/// @param[in] name - level name
	pub fn from_name(name: &str) -> Option<Detail> {
		match name {
			"brief" => Some(Detail::Brief),
			"normal" => Some(Detail::Normal),
			"full" => Some(Detail::Full),
			_ => None,
		}
	}
}

/// Dumps the definition views of the definitions of `module` in source order, separated by blank
/// lines. Callers use programs that passed the static semantics and the shape checks without
/// errors.
///
/// @param[in] program - the loaded program
/// @param[in] semantics - result of the static semantics
/// @param[in] map - source texts of the program, for the text of calls
/// @param[in] module - the module, usually [`Program::root`]
/// @param[in] detail - what to show
pub fn dump(
	program: &Program,
	semantics: &Semantics,
	map: &SourceMap,
	module: ModuleId,
	detail: Detail,
) -> String {
	let mut out = String::new();
	let Some(loaded) = program.module(module) else { return out };
	let comments = &loaded.parsed.comments;
	for index in 0..loaded.parsed.file.definitions.len() {
		let id = DefinitionId { module, index };
		let Some(definition) = program.definition(id) else { continue };
		if definition.kind == DefinitionKind::Op && detail < Detail::Full {
			continue;
		}
		let Some(view) = definition_view(program, semantics, id) else { continue };
		if !out.is_empty() {
			out.push('\n');
		}
		write_view(&mut out, program, map, comments, &view, detail);
	}
	out
}

fn write_view(
	out: &mut String,
	program: &Program,
	map: &SourceMap,
	comments: &[Span],
	view: &DefinitionView<'_>,
	detail: Detail,
) {
	let definition = view.definition;
	let _ = writeln!(out, "{} {}", definition.kind.as_str(), definition.name.name);
	let mut lines: Vec<(usize, usize, String)> = Vec::new();
	for (order, binding) in view.bindings.iter().enumerate() {
		let line = match &binding.shape {
			Some(shape) => format!("{}: {shape}", binding.id),
			None => binding.id.clone(),
		};
		lines.push((binding.span.start, order, line));
	}
	if detail >= Detail::Normal {
		for (order, (span, callee)) in view.callees.iter().enumerate() {
			let Some(callee) = program.definition(*callee) else { continue };
			let text = source_text(map, comments, *span);
			lines.push((
				span.start,
				view.bindings.len() + order,
				format!("{text} -> {}", callee.name.name),
			));
		}
	}
	sort_by_key(&mut lines, |(start, order, _)| (*start, *order));
	for (_, _, line) in lines {
		let _ = writeln!(out, "  {line}");
	}
}

/// Returns the source text of `span` on one line: comments are left out, and every line break
/// with the whitespace around it becomes one space.
fn source_text(map: &SourceMap, comments: &[Span], span: Span) -> String {
	let text = map.text(span.source);
	let mut parts = String::new();
	let mut cursor = span.start;
	for comment in comments.iter().filter(|c| c.source == span.source) {
		if comment.start >= cursor && comment.end <= span.end {
			parts.push_str(text.get(cursor..comment.start).unwrap_or(""));
			cursor = comment.end;
		}
	}
	parts.push_str(text.get(cursor..span.end).unwrap_or(""));
	let lines: Vec<&str> = parts.lines().map(str::trim).filter(|line| !line.is_empty()).collect();
	lines.join(" ")
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::diag::{Diagnostics, render_all};
	use crate::modules::{MemoryLoader, load_program};
	use crate::semantics::check_program;
	use crate::shapes::check_shapes;

	fn dump_of(text: &str, detail: Detail) -> String {
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_program(
			"t.sinnd",
			text.as_bytes().to_vec(),
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		let semantics = check_program(&program, &mut diagnostics);
		check_shapes(&program, &semantics, &mut diagnostics);
		assert!(!diagnostics.has_errors(), "{}", render_all(&map, &diagnostics));
		dump(&program, &semantics, &map, program.root(), detail)
	}

	const TEXT: &str = "op Twice(x: [N]) -> y: [N]\n\nlayer L(x: [N, D]; out: int) -> y {\n    param w: [D, out]\n    y = x * # weights\n        w\n    y = Twice(y[0])\n}\n";

	#[test]
	fn dumps_bindings_and_callees_in_source_order() {
		assert_eq!(
			dump_of(TEXT, Detail::Normal),
			"layer L\n  x: [N, D]\n  w: [D, out]\n  y: [N, out]\n  x * w -> MatMul\n  y#2: [out]\n  Twice(y[0]) -> Twice\n"
		);
	}

	#[test]
	fn brief_leaves_out_callees_and_full_adds_ops() {
		assert_eq!(
			dump_of(TEXT, Detail::Brief),
			"layer L\n  x: [N, D]\n  w: [D, out]\n  y: [N, out]\n  y#2: [out]\n"
		);
		assert!(dump_of(TEXT, Detail::Full).starts_with("op Twice\n  x: [N]\n"));
	}

	#[test]
	fn detail_names() {
		assert_eq!(Detail::from_name("brief"), Some(Detail::Brief));
		assert_eq!(Detail::from_name("full"), Some(Detail::Full));
		assert_eq!(Detail::from_name("all"), None);
	}
}
