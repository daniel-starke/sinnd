//! Test support: runs SiNND text through the pipeline and dumps the charts of both front ends.

use super::definition::definition_chart;
use super::elaborated::elaborated_chart;
use super::{Chart, ChartOptions};
use sinnd::diag::{Diagnostics, render_all};
use sinnd::elaborate::elaborate;
use sinnd::modules::{MemoryLoader, load_program};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd::view::definition_view;

/// The chart of the only model of `text`, elaborated.
#[track_caller]
pub fn elaborated(text: &str, options: ChartOptions) -> Chart {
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
	let model = program.select_model(None, &mut diagnostics).expect("one model");
	let graph = elaborate(&program, &semantics, model, &[], &mut diagnostics);
	let graph = graph.unwrap_or_else(|| panic!("{}", render_all(&map, &diagnostics)));
	elaborated_chart(&graph, &program, &options)
}

/// The chart of definition `name` of `text` in the definition view.
#[track_caller]
pub fn definition(text: &str, name: &str) -> Chart {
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
	let id = program
		.definition_ids()
		.find(|id| program.definition(*id).is_some_and(|d| d.name.name == name))
		.expect("the definition");
	let view = definition_view(&program, &semantics, id).expect("a view");
	definition_chart(&program, &view)
}

/// Asserts that the dump of `chart` contains every line of `expected` (trimmed), in order.
#[track_caller]
pub fn has_lines(chart: &Chart, expected: &str) {
	let dumped = chart.dump();
	let lines: Vec<&str> = dumped.lines().map(str::trim).collect();
	let mut at = 0;
	for line in expected.lines().map(str::trim).filter(|line| !line.is_empty()) {
		match lines[at..].iter().position(|candidate| *candidate == line) {
			Some(offset) => at += offset + 1,
			None => panic!("no line `{line}` (in order) in:\n{dumped}"),
		}
	}
}
