//! Unit tests of elaboration: graph dumps of small models, stable ids (spec §15.1), member paths
//! (interop §3.6), instances (spec §9.2), loops and branches (spec §12), and the errors of the
//! rules of the spec sections named in the test names.

use super::*;
use crate::diag::{Code, render_all};
use crate::graph::dump::dump;
use crate::modules::{MemoryLoader, load_program};
use crate::parser::parse_expression;
use crate::semantics::check_program;
use crate::shapes::check_shapes;
use crate::source::SourceMap;
use crate::testing::{Lcg, random_iterations};

/// Loads, checks and elaborates `text` with the `-D` values `defines` (`name=value`); returns the
/// dump (empty on errors), the codes and the rendered diagnostics. The checks before elaboration
/// must pass.
fn run(text: &str, defines: &[&str]) -> (String, Vec<Code>, String) {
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
	assert!(!diagnostics.has_errors(), "semantic errors:\n{}", render_all(&map, &diagnostics));
	check_shapes(&program, &semantics, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "shape errors:\n{}", render_all(&map, &diagnostics));
	let model = program.select_model(None, &mut diagnostics).expect("one model");
	let mut overrides = Vec::new();
	for define in defines {
		let (name, value) = define.split_once('=').expect("name=value");
		let source = map.add(format!("-D {name}"), format!("{name}={value}"));
		let name_span = crate::source::Span::new(source, 0, name.len());
		let value = parse_expression(source, map.text(source), name.len() + 1, &mut diagnostics)
			.expect("a valid expression");
		overrides.push(Override { name: Ident { name: name.to_owned(), span: name_span }, value });
	}
	let graph = elaborate(&program, &semantics, model, &overrides, &mut diagnostics);
	let codes = diagnostics.items().iter().map(|d| d.code).collect();
	let dumped = graph.map(|graph| dump(&graph, &program)).unwrap_or_default();
	(dumped, codes, render_all(&map, &diagnostics))
}

#[track_caller]
fn graph(text: &str) -> String {
	let (dumped, codes, rendered) = run(text, &[]);
	assert!(codes.is_empty(), "unexpected diagnostics:\n{rendered}");
	dumped
}

#[track_caller]
fn rejects(text: &str, defines: &[&str], code: Code) -> String {
	let (_, codes, rendered) = run(text, defines);
	assert!(codes.contains(&code), "expected {code}, got:\n{rendered}");
	rendered
}

/// The dump lines that contain `needle`.
fn lines_with<'a>(dumped: &'a str, needle: &str) -> Vec<&'a str> {
	dumped.lines().filter(|line| line.contains(needle)).collect()
}

#[track_caller]
fn has(dumped: &str, needle: &str) {
	assert!(dumped.contains(needle), "no `{needle}` in:\n{dumped}");
}

#[test]
fn ids_take_binding_names_and_op_names_15_1() {
	let dumped = graph(
		"model M(x: [N, 4]) -> (y: [N, 4]) {\n    y = abs(x)\n    y = abs(abs(y))\n    y = y + (y)\n}\n",
	);
	has(&dumped, "input M/x: [N, 4]");
	has(&dumped, "op M/y = abs(x=M/x)");
	has(&dumped, "op M/abs = abs(x=M/y)");
	has(&dumped, "op M/y#2 = abs(x=M/abs)");
	has(&dumped, "op M/y#3 = Add \"+\"(a=M/y#2, b=M/y#2)");
	has(&dumped, "output y = M/y#3: [N, 4]");
}

#[test]
fn layer_inputs_are_first_bindings_6_2() {
	let dumped = graph(
		"layer L(x: [N, 4]) -> y {\n    x = abs(x)\n    y = x\n}\n\nmodel M(x: [N, 4]) -> (y) {\n    y = L(x)\n}\n",
	);
	has(&dumped, "layer M/L = L(x=M/x) -> M/L/x#2");
	has(&dumped, "op M/L/x#2 = abs(x=M/x)");
}

#[test]
fn bindings_without_node_count_15_1() {
	// `x = L(x)` names the layer node after its callee, but counts the binding of `x`
	let dumped = graph(
		"layer L(x: [N, 4]) -> y {\n    y = abs(x)\n}\n\nmodel M(x: [N, 4]) -> (y) {\n    x = L(x)\n    x = abs(x)\n    y = x\n}\n",
	);
	has(&dumped, "layer M/L = L(x=M/x)");
	has(&dumped, "op M/x#3 = abs(x=M/L/y)");
}

#[test]
fn loops_get_numbered_segments_15_1() {
	let dumped = graph(
		"model M(x: [N, 4]) -> (y) {\n    for i in 0:2 {\n        x = abs(x)\n    }\n    for i in 0:2 {\n        x = abs(x)\n    }\n    y = x\n}\n",
	);
	has(&dumped, "for M/for × 2");
	has(&dumped, "op M/for[1]/x = abs(x=M/for[0]/x)");
	has(&dumped, "for M/for#2 × 2");
	has(&dumped, "op M/for#2[0]/x = abs(x=M/for[1]/x)");
	has(&dumped, "output y = M/for#2[1]/x");
}

#[test]
fn groups_add_segments_but_keep_counting_15_1() {
	let dumped = graph(
		"model M(x: [N, 4]) -> (y) {\n    group \"G\" {\n        x = abs(x)\n    }\n    group \"G\" {\n        x = abs(x)\n    }\n    y = abs(x)\n}\n",
	);
	has(&dumped, "group M/G \"G\"");
	has(&dumped, "op M/G/x#2 = abs(x=M/x)");
	has(&dumped, "group M/G#2 \"G\"");
	has(&dumped, "op M/G#2/x#3 = abs(x=M/G/x#2)");
	has(&dumped, "op M/y = abs(x=M/G#2/x#3)");
}

#[test]
fn annotations_attach_to_nodes_and_clusters_13() {
	let dumped = graph(
		"model M(x: [N, 4]) -> (y) {\n    @label(\"one\") x = abs(x)\n    @hidden y = abs(abs(x))\n}\n",
	);
	has(&dumped, "op M/x#2 = abs(x=M/x) -> M/x#2: [N, 4] @label(\"one\")");
	has(&dumped, "cluster M/@cluster @hidden");
	has(&dumped, "    op M/abs = abs(x=M/x#2)");
}

#[test]
fn docstrings_document_the_item_above_14() {
	let dumped = graph(
		"model M(x: [N, 4]) -> (y) {\n    \"\"\"The model.\"\"\"\n    y = abs(x)\n    \"Absolute values.\"\n    param w: [4]\n    \"A weight.\"\n}\n",
	);
	has(&dumped, "  doc \"The model.\"");
	has(&dumped, "op M/y = abs(x=M/x) -> M/y: [N, 4]\n    doc \"Absolute values.\"");
	has(&dumped, "param w -> M/w: [4]\n    doc \"A weight.\"");
}

#[test]
fn fresh_calls_own_their_params_9_2() {
	let dumped = graph(
		"import std.nn\n\nmodel M(x: [N, 4]) -> (y) {\n    y = Linear(Linear(x, out=4), out=4)\n}\n",
	);
	has(&dumped, "param Linear.weight -> M/Linear/weight: [4, 4]");
	has(&dumped, "param y.weight -> M/y/weight: [4, 4]");
}

#[test]
fn shared_layer_instances_share_all_params_9_2() {
	let dumped = graph(
		"import std.nn\n\nlayer L(x: [N, 4]) -> y {\n    param w: [4, 4]\n    y = Linear(x * w, out=4)\n}\n\nmodel M(a: [N, 4], b: [N, 4]) -> (c, d) {\n    let l = L\n    c = l(a)\n    d = l(b)\n}\n",
	);
	has(&dumped, "layer M/l = L(x=M/a) shared l -> M/l/y");
	has(&dumped, "layer M/l#2 = L(x=M/b) shared l -> M/l#2/y");
	assert_eq!(lines_with(&dumped, "param l.w ").len(), 1, "{dumped}");
	assert_eq!(lines_with(&dumped, "param l/y.weight ").len(), 1, "{dumped}");
	has(&dumped, "op M/l#2/MatMul = MatMul \"*\"(a=M/b, b=M/l/w)");
	has(&dumped, "params(weight=M/l/y/weight, bias=M/l/y/bias) -> M/l#2/y");
}

#[test]
fn shared_op_instances_and_member_access_9_2() {
	let dumped = graph(
		"import std.nn\n\nmodel M(tokens: [N, T]) -> (y) {\n    let embed = Embedding(; num=10, dim=4)\n    w = embed.weight\n    x = embed(tokens)\n    y = x * w'\n}\n",
	);
	assert_eq!(lines_with(&dumped, "param embed.weight ").len(), 1, "{dumped}");
	has(
		&dumped,
		"op M/x = Embedding(tokens=M/tokens; num=10, dim=4) shared embed params(weight=M/embed/weight)",
	);
	has(&dumped, "op M/Transpose = Transpose \"'\"(x=M/embed/weight)");
}

#[test]
fn member_paths_through_nested_instances_interop_3_6() {
	let dumped = graph(
		"import std.nn\n\nlayer Enc(x: [N, 4]) -> y {\n    let proj = Linear(; out=4)\n    y = proj(Linear(x, out=4))\n}\n\nmodel M(x: [N, 4]; depth: int = 2) -> (y) {\n    let enc = Enc\n    h = enc(x)\n    y = h * enc.proj.weight\n    let blocks = for i in 0:depth {\n        yield Linear(; out=4)\n    }\n    for i in 0:depth {\n        y = blocks[i](y)\n    }\n    y = Enc(y)\n}\n",
	);
	has(&dumped, "param enc.proj.weight -> M/enc/proj/weight: [4, 4]");
	has(&dumped, "param enc/Linear.weight -> M/enc/Linear/weight: [4, 4]");
	has(&dumped, "param blocks[1].weight -> M/blocks[1]/weight: [4, 4]");
	has(&dumped, "op M/for[1]/y = Linear(x=M/for[0]/y; out=4, use_bias=true) shared blocks[1]");
	has(&dumped, "param Enc.proj.weight -> M/Enc/proj/weight");
	has(&dumped, "param Enc/Linear.weight -> M/Enc/Linear/weight");
}

#[test]
fn templates_make_fresh_instances_9_3() {
	let dumped = graph(
		"import std.nn\n\nlayer Twice(x: [N, 4]; f: layer) -> y {\n    y = f(f(x))\n}\n\nmodel M(x: [N, 4]) -> (y) {\n    let shared = Linear(; out=4)\n    y = Twice(x, f=Linear(; out=4))\n    y = Twice(y, f=shared)\n}\n",
	);
	has(&dumped, "param Twice/Linear.weight");
	has(&dumped, "param Twice/y.weight");
	assert_eq!(lines_with(&dumped, "param shared.weight ").len(), 1, "{dumped}");
	has(&dumped, "f=<instance shared>");
}

#[test]
fn scan_carries_and_stacks_12_6() {
	let dumped = graph(
		"import std.nn\n\nmodel M(x: [N, T, 4], z: [N, T, 4]) -> (ys: [N, T, 4], h: [N, 4]) {\n    h = zeros([N, 4])\n    ys = scan (a, b) in (x, z), axis=1, reverse=true {\n        h = tanh(a .+ b .+ h)\n        yield h\n    }\n}\n",
	);
	has(
		&dumped,
		"scan M/scan axis=1 reverse=true (a=M/x, b=M/z, h=M/h) -> M/scan:h: [N, 4], M/scan:ys: [N, T, 4]",
	);
	has(&dumped, "element M/scan/a: [N, 4]");
	has(&dumped, "carry h = M/scan/h: [N, 4] -> M/scan/h#2");
	has(&dumped, "yield M/scan/h#2");
	has(&dumped, "output h = M/scan:h: [N, 4]");
}

#[test]
fn while_bodies_reach_a_fixpoint_once_12_7() {
	let dumped = graph(
		"model M(tok: [N, 1]) -> (seq: [N, _]) {\n    seq = tok\n    while !All(seq .== 0), max=4 {\n        seq = Concat(seq, tok, axis=1)\n    }\n}\n",
	);
	assert_eq!(lines_with(&dumped, "op M/while/seq#2 = Concat").len(), 1, "{dumped}");
	has(&dumped, "carry seq = M/while/seq: [N, _] -> M/while/seq#2");
	has(&dumped, "output seq = M/while:seq: [N, _]");
}

#[test]
fn cond_lanes_merge_names_12_3() {
	let dumped = graph(
		"model M(x: [N, 4], c: []) -> (y) {\n    y = x\n    cond c {\n        y = abs(x)\n    }\n}\n",
	);
	has(&dumped, "cond M/cond (condition=M/c) -> M/cond:y: [N, 4]");
	has(&dumped, "merge y = M/cond[0]/y | M/x");
	has(&dumped, "lane M/cond[0]");
	has(&dumped, "lane M/cond[1]");
}

#[test]
fn output_selection_and_variadic_outputs_9_1() {
	let dumped = graph(
		"import std.nn\n\nmodel M(x: [N, 4], h: [N, 8], c: [N, 8]) -> (h2, a, b) {\n    h2 = LSTMCell(x, h, c, hidden=8).h\n    (a, b) = Split(x, (1, 3), axis=1)\n}\n",
	);
	has(&dumped, "-> M/LSTMCell:h: [N, 8], M/LSTMCell:c: [N, 8]");
	has(&dumped, "output h2 = M/LSTMCell:h");
	has(&dumped, "-> M/Split:ys[0]: [N, 1], M/Split:ys[1]: [N, 3]");
}

#[test]
fn static_scalars_become_constants_8_5() {
	let dumped = graph("model M(m: [N], x: [N]) -> (y) {\n    y = Where(m, x, 0.5) .* 2\n}\n");
	has(&dumped, "const M/Const = 0.5 -> M/Const: []");
	has(&dumped, "op M/Where = Where(condition=M/m, a=M/x, b=M/Const)");
	has(&dumped, "const M/Const#2 = 2");
}

#[test]
fn recursion_ends_by_static_condition_5_4() {
	let dumped = graph(
		"layer Down(x: [N, 4]; depth: int) -> y {\n    y = abs(x)\n    if depth > 0 {\n        y = Down(y, depth=depth - 1)\n    }\n}\n\nmodel M(x: [N, 4]) -> (y) {\n    y = Down(x, depth=2)\n}\n",
	);
	has(&dumped, "layer M/Down/Down/Down = Down(x=M/Down/Down/y; depth=0)");
}

#[test]
fn rejects_endless_recursion_5_4() {
	let text = "layer Loop(x: [N, 4]) -> y {\n    y = Loop(abs(x))\n}\n\nmodel M(x: [N, 4]) -> (y) {\n    y = Loop(x)\n}\n";
	rejects(text, &[], Code::RecursionTooDeep);
}

#[test]
fn rejects_too_many_iterations() {
	let text = "model M(x: [N, 4]) -> (y) {\n    for i in 0:5000 {\n        x = abs(x)\n    }\n    y = x\n}\n";
	rejects(text, &[], Code::UnrollTooLarge);
}

#[test]
fn overrides_replace_defaults_and_supply_hparams_5_4() {
	let text = "import std.nn\n\nmodel M(x: [N, 4]; out: int, act: layer = ReLU, eps: float = 1) -> (y) {\n    y = act(Linear(x, out=out))\n}\n";
	let (dumped, codes, rendered) = run(text, &["out=3", "act=SiLU", "eps=2"]);
	assert!(codes.is_empty(), "{rendered}");
	has(&dumped, "hparam out = 3");
	has(&dumped, "hparam act = SiLU");
	has(&dumped, "hparam eps = 2.0");
	has(&dumped, "op M/y = SiLU");
	rejects(text, &[], Code::MissingModelHparam);
	rejects(text, &["out=3", "outs=4"], Code::InvalidOverride);
	rejects(text, &["out=3", "out=4"], Code::InvalidOverride);
	rejects(text, &["out=1.5"], Code::TypeMismatch);
	rejects(text, &["out=3", "act=2"], Code::TypeMismatch);
}

#[test]
fn rejects_static_control_on_symbolic_dims_7_4() {
	let model = |body: &str| format!("model M(x: [N, 4]) -> (y) {{\n{body}    y = x\n}}\n");
	rejects(&model("    if N > 2 {\n        x = abs(x)\n    }\n"), &[], Code::Undecidable);
	rejects(&model("    for i in 0:N {\n        x = abs(x)\n    }\n"), &[], Code::NotConcrete);
	rejects(&model("    param w: [N, 4]\n"), &[], Code::NotConcrete);
	let text = "import std.nn\n\nmodel M(x: [N, C]) -> (y) {\n    y = Linear(x, out=4)\n}\n";
	let rendered = rejects(text, &[], Code::NotConcrete);
	assert!(
		rendered.contains("the shape of `param weight` of `Linear` must be concrete"),
		"{rendered}"
	);
}

#[test]
fn checks_asserts_with_concrete_values_12_9() {
	let text = "layer L(x: [N, D]; heads: int) -> y {\n    assert D % heads == 0, \"heads must divide D\"\n    y = abs(x)\n}\n\nmodel M(x: [N, 6]; heads: int = 4) -> (y) {\n    assert N > 0\n    y = L(x, heads=heads)\n}\n";
	let (_, codes, rendered) = run(text, &[]);
	assert_eq!(codes, vec![Code::UndecidableAssert, Code::AssertionFailed], "{rendered}");
	assert!(rendered.contains("in `M/L`"), "{rendered}");
	let (_, codes, rendered) = run(text, &["heads=3"]);
	assert_eq!(codes, vec![Code::UndecidableAssert], "{rendered}");
}

#[test]
fn warns_about_undecidable_dims_of_shared_instances_9_2() {
	let model = |first: &str, second: &str, body: &str| {
		format!(
			"import std.nn\n\nlayer Norm(x: [N, T, D]) -> (y: [N, T, D]) {{\n    y = LayerNorm(x)\n}}\n\nmodel M(a: {first}, b: {second}) -> (p, q) {{\n{body}    p = f(a)\n    q = f(b)\n}}\n"
		)
	};
	let norm = "    let f = LayerNorm\n";
	for (first, second, body, expected) in [
		("[N, 32, 8]", "[N, T, 8]", norm, vec![Code::UndecidableSharedDim]),
		("[N, T, 8]", "[N, L, 8]", norm, vec![Code::UndecidableSharedDim]),
		("[N, T, 8]", "[N, T, 8]", norm, vec![]),
		// the parameters of these depend on the last dim only
		("[N, 32, 8]", "[N, T, 8]", "    let f = Norm\n", vec![]),
		("[N, 32, 8]", "[M, T, 8]", "    let f = Linear(; out=4)\n", vec![]),
	] {
		let (_, codes, rendered) = run(&model(first, second, body), &[]);
		assert_eq!(codes, expected, "{first} {second} {body}: {rendered}");
	}
}

#[test]
fn shared_instances_trace_loop_variables_9_2() {
	let model = |second: &str| {
		format!(
			"import std.nn\n\nlayer L(x: [N, T, D]) -> (y: [N, T, D]) {{\n    y = x\n    for i in 0:3 {{\n        if i % 2 == 0 {{\n            y = Linear(y, out=D)\n        }}\n    }}\n}}\n\nmodel M(a: [N, 6, 8], b: {second}) -> (p, q) {{\n    let l = L\n    p = l(a)\n    q = l(b)\n}}\n"
		)
	};
	// the condition does not depend on `T`, so `T` binds anew
	for second in ["[N, S, 8]", "[N, 5, 8]"] {
		let (_, codes, rendered) = run(&model(second), &[]);
		assert_eq!(codes, vec![], "{rendered}");
	}
}

#[test]
fn elaboration_is_deterministic() {
	let text = "import std.nn\n\nmodel M(x: [N, 4]) -> (y) {\n    let l = Linear(; out=4)\n    for i in 0:3 {\n        x = l(ReLU(Linear(x, out=4)))\n    }\n    y = x\n}\n";
	assert_eq!(graph(text), graph(text));
}

/// A random program: layers that call each other (also recursively, maybe without end), loops
/// with random and sometimes huge counts, groups, branches and shared instances.
fn random_program(random: &mut Lcg) -> String {
	let layers = 1 + random.below(4);
	let mut text = String::from("import std.nn\n\n");
	for index in 0..layers {
		text.push_str(&format!("layer L{index}(x: [N, 4]; depth: int = 2) -> y {{\n"));
		for _ in 0..1 + random.below(4) {
			let callee = random.below(layers);
			let statement = match random.below(8) {
				0 => "    x = ReLU(x)\n".to_owned(),
				1 => "    x = x + Linear(x, out=4)\n".to_owned(),
				2 => format!(
					"    if depth > 0 {{\n        x = L{callee}(x, depth=depth - 1)\n    }}\n"
				),
				3 => format!("    x = L{callee}(x, depth=depth)\n"),
				4 => {
					let count = [0, 1, 3, 70, 5000][random.below(5) as usize];
					format!("    for i in 0:{count} {{\n        x = abs(x)\n    }}\n")
				}
				5 => "    group \"G\" {\n        x = abs(x)\n    }\n".to_owned(),
				6 => "    x = Linear(; out=4)(x)\n".to_owned(),
				_ => format!(
					"    if depth > 1 {{\n        x = L{callee}(abs(x), depth=depth - 2)\n    }}\n"
				),
			};
			text.push_str(&statement);
		}
		text.push_str("    y = x\n}\n\n");
	}
	let depth = random.below(6);
	text.push_str(&format!("model M(x: [N, 4]) -> (y) {{\n    y = L0(x, depth={depth})\n}}\n"));
	text
}

#[test]
fn random_programs_elaborate_without_panic() {
	let mut random = Lcg::new(9);
	// a program can elaborate up to the graph limit, so long runs use a thousandth
	for _ in 0..(random_iterations(50_000) / 1000).max(1) {
		let text = random_program(&mut random);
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
		if diagnostics.has_errors() {
			continue;
		}
		check_shapes(&program, &semantics, &mut diagnostics);
		let Some(model) = program.select_model(None, &mut diagnostics) else { continue };
		if let Some(graph) = elaborate(&program, &semantics, model, &[], &mut diagnostics) {
			assert!(graph.nodes.len() <= MAX_NODES);
			dump(&graph, &program);
		}
	}
}

#[test]
fn op_params_keep_annotations_and_docstrings_13() {
	let dumped = graph(
		"op Scale(x: [N, C]) -> (y: [N, C]) {\n    @init(:ones) param w: [C]\n    \"The scale.\"\n}\n\nmodel M(x: [N, 4]) -> (y) {\n    y = Scale(x)\n}\n",
	);
	has(&dumped, "param y.w -> M/y/w: [4] @init(:ones)\n    doc \"The scale.\"");
}

#[test]
fn op_errors_in_layer_bodies_name_the_instance() {
	let text = "import std.nn\n\nlayer L(x: [N, C, H, W]; groups: int) -> y {\n    y = Conv(x, out=4, kernel=1, groups=groups)\n}\n\nmodel M(x: [N, 3, 8, 8]) -> (y) {\n    y = L(x, groups=2)\n}\n";
	let rendered = rejects(text, &[], Code::AssertionFailed);
	assert!(rendered.contains("in `M/L`"), "{rendered}");
}

/// Elaborates the decomposition layer `name` (interop §4.4) with the given inputs and
/// hyper-parameters; returns the dump.
fn decomposition(name: &str, inputs: &[LayerInput], hparams: &[(&str, Value)]) -> String {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let file = crate::modules::STD_DECOMPOSITIONS
		.iter()
		.find(|file| file.source.contains(&format!("layer {name}(")))
		.expect("a decomposition file");
	let program = crate::modules::load_decomposition(file, &mut map, &mut diagnostics);
	let semantics = check_program(&program, &mut diagnostics);
	let layer = program.select_definition(name, &mut diagnostics).expect("the layer");
	let hparams: Vec<_> = hparams.iter().map(|(n, v)| ((*n).to_owned(), v.clone())).collect();
	let graph = elaborate_layer(&program, &semantics, layer, inputs, &hparams, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "{}", render_all(&map, &diagnostics));
	dump(&graph.expect("a graph"), &program)
}

/// interop §4.4: a decomposition elaborates with the shapes and hyper-parameters of the op call;
/// its params are bare names of the root instance
#[test]
fn elaborates_a_decomposition_layer_4_4() {
	let shape = ShapeValue::Ranked(vec![crate::statics::Int::symbol("N"), 4.into()]);
	let hparams = [("out", Value::Int(3.into())), ("use_bias", Value::Bool(Some(true)))];
	let dumped = decomposition("Linear", &[LayerInput::Tensor(shape.clone())], &hparams);
	assert_eq!(
		dumped,
		"\
model Linear
  doc \"`MatMul`, then `Add` of the bias.\"
  hparam out = 3
  hparam use_bias = true
  input Linear/x: [N, 4]
  param weight -> Linear/weight: [4, 3]
  op Linear/y = MatMul \"*\"(a=Linear/x, b=Linear/weight) -> Linear/y: [N, 3]
  param bias -> Linear/bias: [3]
  op Linear/y#2 = Add \".+\"(a=Linear/y, b=Linear/bias) -> Linear/y#2: [N, 3]
  output y = Linear/y#2: [N, 3]
"
	);
	let parts = LayerInput::Variadic(vec![shape.clone(), shape]);
	let dumped = decomposition("Stack", &[parts], &[("axis", Value::Int(1.into()))]);
	assert!(dumped.contains("input Stack/xs[1]: [N, 4]"), "{dumped}");
	assert!(dumped.contains("output y = Stack/y: [N, 2, 4]"), "{dumped}");
}

/// Elaborates one call of the std op `name` with the given inputs and hyper-parameters; returns
/// the dump.
fn op_call(
	module: crate::modules::StdModule,
	name: &str,
	inputs: &[LayerInput],
	hparams: &[(&str, Value)],
) -> String {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let text = b"import std.nn\n".to_vec();
	let program =
		load_program("t.sinnd", text, &mut MemoryLoader::new(), &mut map, &mut diagnostics);
	let semantics = check_program(&program, &mut diagnostics);
	let op = program.std_definition(module, name).expect("the op");
	let hparams: Vec<_> = hparams.iter().map(|(n, v)| ((*n).to_owned(), v.clone())).collect();
	let graph = elaborate_op(&program, &semantics, op, inputs, &hparams, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "{}", render_all(&map, &diagnostics));
	dump(&graph.expect("a graph"), &program)
}

/// interop §5.1: one op call elaborates with its defaults, inferred and static names and params
#[test]
fn elaborates_one_op_call() {
	use crate::modules::StdModule;
	use crate::statics::Int;
	let x = ShapeValue::Ranked(vec![Int::symbol("N"), 3.into(), 8.into(), 8.into()]);
	let hparams = [("out", Value::Int(4.into())), ("kernel", Value::Int(3.into()))];
	let dumped = op_call(StdModule::Nn, "Conv", &[LayerInput::Tensor(x.clone())], &hparams);
	assert!(dumped.contains("param Conv.weight -> Conv/Conv/weight: [4, 3, 3, 3]"), "{dumped}");
	assert!(dumped.contains("-> Conv/Conv: [N, 4, 6, 6]"), "{dumped}");
	assert!(dumped.contains("output y = Conv/Conv: [N, 4, 6, 6]"), "{dumped}");
	let parts = LayerInput::Variadic(vec![x.clone(), x]);
	let dumped = op_call(StdModule::Core, "Concat", &[parts], &[("axis", Value::Int(1.into()))]);
	assert!(dumped.contains("output y = Concat/Concat: [N, 6, 8, 8]"), "{dumped}");
}
