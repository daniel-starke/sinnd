//! Golden SVGs of the examples of spec §16: the elaborated charts of the models and the
//! definition charts of the layers, plus a dark and a left-to-right variant. `SINND_BLESS=1`
//! rewrites `tests/svg/<name>.svg`.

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
use sinnd_render::chart::{Chart, ChartOptions};
use sinnd_render::font::EmbeddedFont;
use sinnd_render::{Direction, LayoutOptions, SvgOptions, Theme, render_svg};

/// The code of the first complete block after the heading `heading` of the spec.
fn example(heading: &str) -> String {
	let spec = include_str!("../../../doc/sinnd-spec.md").replace("\r\n", "\n");
	let start = spec.find(&format!("\n{heading}\n")).unwrap_or_else(|| panic!("no `{heading}`"));
	let rest = &spec[start..];
	let code = &rest[rest.find("```sinnd\n").expect("a block") + "```sinnd\n".len()..];
	code[..code.find("```").expect("the block end")].to_owned()
}

/// The chart of `name` in `text`: elaborated for a model, else the definition view.
fn chart(text: &str, name: &str) -> Chart {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let program = load_program(
		"example.sinnd",
		text.as_bytes().to_vec(),
		&mut MemoryLoader::new(),
		&mut map,
		&mut diagnostics,
	);
	let semantics = check_program(&program, &mut diagnostics);
	check_shapes(&program, &semantics, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "errors in {name}");
	let id = program
		.definition_ids()
		.find(|id| program.definition(*id).is_some_and(|d| d.name.name == name))
		.unwrap_or_else(|| panic!("no definition {name}"));
	let definition = program.definition(id).expect("the definition");
	if definition.kind == sinnd::ast::DefinitionKind::Model {
		let graph = elaborate(&program, &semantics, id, &[], &mut diagnostics).expect("a graph");
		elaborated_chart(&graph, &program, &ChartOptions::default())
	} else {
		let view = definition_view(&program, &semantics, id).expect("a view");
		definition_chart(&program, &view)
	}
}

struct Case {
	file: &'static str,
	heading: &'static str,
	definition: &'static str,
	direction: Direction,
	theme: Theme,
}

const fn case(file: &'static str, heading: &'static str, definition: &'static str) -> Case {
	Case { file, heading, definition, direction: Direction::TopBottom, theme: Theme::LIGHT }
}

#[test]
fn spec_examples_render_to_golden_svgs_16() {
	let cases = [
		case("resnet18", "### 16.1 ResNet-18", "ResNet18"),
		case("basic-block", "### 16.1 ResNet-18", "BasicBlock"),
		case("gpt", "### 16.2 Attention and a GPT-style model with tied embeddings", "GPT"),
		case(
			"attention",
			"### 16.2 Attention and a GPT-style model with tied embeddings",
			"Attention",
		),
		case("lstm", "### 16.3 LSTM layer via `scan`", "LSTMLayer"),
		case("gru-cell", "### 16.4 Custom recurrent cell written in SiNND", "MinimalGRUCell"),
		case("greedy-decode", "### 16.5 Greedy decoding via `while` (simplified)", "GreedyDecode"),
		case("fpn", "### 16.6 Feature pyramid with `for … yield`", "FPN"),
		Case {
			theme: Theme::DARK,
			..case(
				"gpt-dark",
				"### 16.2 Attention and a GPT-style model with tied embeddings",
				"GPT",
			)
		},
		Case {
			direction: Direction::LeftRight,
			..case("lstm-left-right", "### 16.3 LSTM layer via `scan`", "LSTMLayer")
		},
		Case {
			direction: Direction::LeftRight,
			..case("resnet18-left-right", "### 16.1 ResNet-18", "ResNet18")
		},
	];
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("svg");
	let mut failures = Vec::new();
	for case in cases {
		let chart = chart(&example(case.heading), case.definition);
		let layout_options = LayoutOptions { direction: case.direction };
		let layout = sinnd_render::layout(&chart, &layout_options, &mut EmbeddedFont);
		let problems = layout.problems(&chart);
		assert!(problems.is_empty(), "{}: {}", case.file, problems.join("\n"));
		let svg_options = SvgOptions { theme: case.theme, ..SvgOptions::default() };
		let svg = render_svg(&chart, &layout_options, &svg_options);
		let golden = directory.join(format!("{}.svg", case.file));
		if bless {
			std::fs::create_dir_all(&directory).unwrap();
			std::fs::write(&golden, &svg).unwrap();
			continue;
		}
		let expected = std::fs::read_to_string(&golden).unwrap_or_default().replace("\r\n", "\n");
		if svg != expected {
			failures.push(format!("{}: SVG differs from {}", case.file, golden.display()));
		}
	}
	assert!(
		failures.is_empty(),
		"golden mismatch (SINND_BLESS=1 rewrites):\n{}",
		failures.join("\n")
	);
}
