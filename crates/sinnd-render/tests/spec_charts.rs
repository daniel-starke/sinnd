//! Charts of every complete ```` ```sinnd ```` block of the spec and the interop document: the
//! elaborated chart of every model and the definition chart of every layer and model of the
//! block. Each chart is checked for consistency (unique ids, parents and children agree, edges
//! reach existing items and ports) and built twice to check determinism. Each is laid out in
//! both directions; the layout must be consistent (see `Layout::problems`) and the SVG
//! deterministic.

#![cfg(feature = "embedded-font")]

use sinnd::diag::Diagnostics;
use sinnd::elaborate::elaborate;
use sinnd::modules::{MemoryLoader, load_program};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd::view::definition_view;
use sinnd_render::chart::definition::definition_chart;
use sinnd_render::chart::elaborated::elaborated_chart;
use sinnd_render::chart::{Chart, ChartOptions, ItemId};
use sinnd_render::font::EmbeddedFont;
use sinnd_render::{Direction, LayoutOptions, SvgOptions, layout, render_svg};
use std::collections::BTreeSet;

/// The complete-file blocks of a Markdown document with their line numbers.
fn complete_blocks(text: &str) -> Vec<(usize, String)> {
	let text = text.replace("\r\n", "\n");
	let mut blocks = Vec::new();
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
		blocks.push((index + 1, code));
	}
	blocks
}

/// Problems of a chart, empty if it is consistent.
fn check_chart(chart: &Chart) -> Vec<String> {
	let mut problems = Vec::new();
	let mut ids = BTreeSet::new();
	for (index, item) in chart.items.iter().enumerate() {
		let id = ItemId(index as u32);
		if !ids.insert(item.id.clone()) {
			problems.push(format!("id `{}` repeats", item.id));
		}
		if !chart.children(item.parent).contains(&id) {
			problems.push(format!("`{}` is not a child of its parent", item.id));
		}
		for child in &item.children {
			if chart.item(*child).and_then(|child| child.parent) != Some(id) {
				problems.push(format!("a child of `{}` has another parent", item.id));
			}
		}
		if !item.kind.has_body() && !item.children.is_empty() {
			problems.push(format!("node `{}` has children", item.id));
		}
	}
	for edge in &chart.edges {
		for (endpoint, output) in [(edge.from, true), (edge.to, false)] {
			let Some(item) = chart.item(endpoint.item) else {
				problems.push("an edge reaches no item".to_owned());
				continue;
			};
			let ports = if output { &item.outputs } else { &item.inputs };
			if endpoint.port.is_some_and(|port| port >= ports.len()) {
				problems.push(format!("an edge reaches a missing port of `{}`", item.id));
			}
		}
	}
	problems
}

#[test]
fn spec_examples_give_consistent_charts() {
	let documents = [
		("doc/sinnd-spec.md", include_str!("../../../doc/sinnd-spec.md")),
		("doc/sinnd-interop.md", include_str!("../../../doc/sinnd-interop.md")),
	];
	let mut charts = 0;
	let mut failures = Vec::new();
	for (document, text) in documents {
		for (line, code) in complete_blocks(text) {
			let mut map = SourceMap::new();
			let mut diagnostics = Diagnostics::new();
			let program = load_program(
				"block.sinnd",
				code.into_bytes(),
				&mut MemoryLoader::new(),
				&mut map,
				&mut diagnostics,
			);
			let semantics = check_program(&program, &mut diagnostics);
			check_shapes(&program, &semantics, &mut diagnostics);
			if diagnostics.has_errors() {
				failures.push(format!("{document}:{line}: errors"));
				continue;
			}
			let root = program.root();
			let ids: Vec<_> = program.definition_ids().filter(|id| id.module == root).collect();
			for id in ids {
				let Some(definition) = program.definition(id) else { continue };
				let mut built = Vec::new();
				if let Some(view) = definition_view(&program, &semantics, id) {
					let first = definition_chart(&program, &view);
					let second = definition_chart(&program, &view);
					built.push(("definition", first == second, first));
				}
				if definition.kind == sinnd::ast::DefinitionKind::Model {
					let mut diagnostics = Diagnostics::new();
					let graph = elaborate(&program, &semantics, id, &[], &mut diagnostics);
					if let Some(graph) = graph {
						for expand in [0, 1, usize::MAX] {
							let options = ChartOptions { expand };
							let first = elaborated_chart(&graph, &program, &options);
							let second = elaborated_chart(&graph, &program, &options);
							built.push(("elaborated", first == second, first));
						}
					}
				}
				for (view, deterministic, chart) in built {
					charts += 1;
					let mut problems = check_chart(&chart);
					if !deterministic {
						problems.push("not deterministic".to_owned());
					}
					for direction in [Direction::TopBottom, Direction::LeftRight] {
						let options = LayoutOptions { direction };
						for problem in layout(&chart, &options, &mut EmbeddedFont).problems(&chart)
						{
							problems.push(format!("{direction:?}: {problem}"));
						}
						let svg = SvgOptions::default();
						if render_svg(&chart, &options, &svg) != render_svg(&chart, &options, &svg)
						{
							problems.push(format!("{direction:?}: SVG not deterministic"));
						}
					}
					if !problems.is_empty() {
						failures.push(format!(
							"{document}:{line}: {view} chart of {}: {}\n{}",
							definition.name.name,
							problems.join("; "),
							chart.dump()
						));
					}
				}
			}
		}
	}
	assert!(charts > 20, "only {charts} charts built");
	assert!(failures.is_empty(), "{}", failures.join("\n"));
}
