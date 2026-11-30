//! Unit tests of graph rewriting (spec §15.3): rewritten graph dumps of small models with rule
//! files, the boundary checks for shared values, constraints, ids, and the diagnostics of rules.

use super::*;
use crate::diag::{Code, render_all};
use crate::elaborate::elaborate;
use crate::graph::dump::dump;
use crate::modules::{MemoryLoader, load_program_with};
use crate::semantics::check_program;
use crate::shapes::check_shapes;
use crate::source::SourceMap;

/// Loads `model` with the rule file `rules`, elaborates the model and rewrites it; returns the
/// dump of the rewritten graph, the number of replaced matches and the diagnostics.
fn run(model: &str, rules: &str) -> (String, usize, Vec<Code>, String) {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let (program, modules) = load_program_with(
		"m.sinnd",
		model.as_bytes().to_vec(),
		vec![("rules.sinnd".to_owned(), rules.as_bytes().to_vec())],
		&mut MemoryLoader::new(),
		&mut map,
		&mut diagnostics,
	);
	let semantics = check_program(&program, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "semantic errors:\n{}", render_all(&map, &diagnostics));
	check_shapes(&program, &semantics, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "shape errors:\n{}", render_all(&map, &diagnostics));
	let rules = collect_rules(&program, &modules, &mut diagnostics);
	let model = program.select_model(None, &mut diagnostics).expect("one model");
	let mut graph =
		elaborate(&program, &semantics, model, &[], &mut diagnostics).expect("elaborates");
	let original = graph.clone();
	let replaced = rewrite(&program, &semantics, &rules, &mut graph);
	check_invariants(&graph);
	if replaced == 0 {
		assert_eq!(graph, original, "a rewrite without matches changes nothing");
	}
	let codes = diagnostics.items().iter().map(|d| d.code).collect();
	(dump(&graph, &program), replaced, codes, render_all(&map, &diagnostics))
}

/// The structure of a rewritten graph stays consistent: parents and children agree, every node is
/// reached once from the roots, ids are unique and values are named after their producers.
fn check_invariants(graph: &Graph) {
	let mut seen = vec![false; graph.nodes.len()];
	let mut stack: Vec<(Option<NodeId>, NodeId)> =
		graph.roots.iter().map(|&node| (None, node)).collect();
	while let Some((parent, node)) = stack.pop() {
		let info = graph.node(node).expect("node exists");
		assert_eq!(info.parent, parent, "parent of {}", info.id);
		assert!(!std::mem::replace(&mut seen[node.0 as usize], true), "{} reached twice", info.id);
		stack.extend(info.children.iter().map(|&child| (Some(node), child)));
	}
	assert!(seen.iter().all(|&reached| reached), "every node is reached from the roots");
	let ids: BTreeSet<&str> = graph.nodes.iter().map(|node| node.id.as_str()).collect();
	assert_eq!(ids.len(), graph.nodes.len(), "ids are unique");
	for value in &graph.values {
		if let crate::graph::Producer::Node { node, .. } = value.producer {
			let producer = &graph.nodes[node.0 as usize].id;
			assert!(value.name.starts_with(producer.as_str()), "{} of {producer}", value.name);
		}
	}
}

#[track_caller]
fn rewritten(model: &str, rules: &str) -> (String, usize) {
	let (dumped, replaced, codes, rendered) = run(model, rules);
	assert!(codes.is_empty(), "unexpected diagnostics:\n{rendered}");
	(dumped, replaced)
}

const SWISH: &str = "\
@rewrite
layer Swish(x: [S...]) -> (y: [S...]) {
    y = x .* sigmoid(x)
}
";

#[test]
fn replaces_a_match_with_a_collapsed_layer_node_15_3() {
	let model = "\
model M(x: [N, 4]) -> (y) {
    h = x .* sigmoid(x)
    y = tanh(h)
}
";
	let (dumped, replaced) = rewritten(model, SWISH);
	assert_eq!(replaced, 1);
	let expected = "\
model M
  input M/x: [N, 4]
  layer M/Swish = Swish(x=M/x) -> M/Swish/y @note(\"rewritten\") @collapsed
    op M/Swish/sigmoid = sigmoid(x=M/x) -> M/Swish/sigmoid: [N, 4]
    op M/Swish/y = Mul \".*\"(a=M/x, b=M/Swish/sigmoid) -> M/Swish/y: [N, 4]
  op M/y = tanh(x=M/Swish/y) -> M/y: [N, 4]
  output y = M/y: [N, 4]
";
	assert_eq!(dumped, expected);
}

#[test]
fn keeps_shared_intermediate_values_15_3() {
	// `s` is read by the match and by `z`: replacing the match would hide it
	let model = "\
model M(x: [N, 4]) -> (y, z) {
    s = sigmoid(x)
    y = x .* s
    z = tanh(s)
}
";
	assert_eq!(rewritten(model, SWISH).1, 0);
	// a value of the match that is a model output is read outside it, too
	let model = "\
model M(x: [N, 4]) -> (y, s) {
    s = sigmoid(x)
    y = x .* s
}
";
	assert_eq!(rewritten(model, SWISH).1, 0);
}

#[test]
fn needs_the_same_wiring_15_3() {
	// `x .* sigmoid(z)` reads two values where the pattern reads one
	let model = "\
model M(x: [N, 4], z: [N, 4]) -> (y) {
    y = x .* sigmoid(z)
}
";
	assert_eq!(rewritten(model, SWISH).1, 0);
}

#[test]
fn solves_hyper_parameters_from_shapes_and_branches_15_3() {
	let rules = "\
@rewrite
layer Dense(x: [B..., I]; out: int, use_bias: bool = true) -> (y: [B..., out]) {
    param weight: [I, out]
    y = x * weight
    if use_bias {
        param bias: [out]
        y = y .+ bias
    }
}
";
	let model = "\
model M(x: [N, 4]) -> (y) {
    param w1: [4, 8]
    param b1: [8]
    param w2: [8, 2]
    h = x * w1 .+ b1
    y = h * w2
}
";
	let (dumped, replaced) = rewritten(model, rules);
	assert_eq!(replaced, 2);
	// numbered in body order; the parameters move into the node and keep their member paths
	let expected = "\
model M
  input M/x: [N, 4]
  layer M/Dense = Dense(x=M/x; out=8, use_bias=true) -> M/Dense/y#2 @note(\"rewritten\") @collapsed
    param w1 -> M/Dense/weight: [4, 8]
    param b1 -> M/Dense/bias: [8]
    op M/Dense/y = MatMul \"*\"(a=M/x, b=M/Dense/weight) -> M/Dense/y: [N, 8]
    op M/Dense/y#2 = Add \".+\"(a=M/Dense/y, b=M/Dense/bias) -> M/Dense/y#2: [N, 8]
  layer M/Dense#2 = Dense(x=M/Dense/y#2; out=2, use_bias=false) -> M/Dense#2/y @note(\"rewritten\") @collapsed
    param w2 -> M/Dense#2/weight: [8, 2]
    op M/Dense#2/y = MatMul \"*\"(a=M/Dense/y#2, b=M/Dense#2/weight) -> M/Dense#2/y: [N, 2]
  output y = M/Dense#2/y: [N, 2]
";
	assert_eq!(dumped, expected);
}

#[test]
fn keeps_parameters_read_outside_the_match_15_3() {
	let rules = "\
@rewrite
layer Dense(x: [B..., I]; out: int) -> (y: [B..., out]) {
    param weight: [I, out]
    y = x * weight
}
";
	// `w` is tied: both products read it
	let model = "\
model M(x: [N, 4]) -> (y) {
    param w: [4, 4]
    y = x * w * w
}
";
	assert_eq!(rewritten(model, rules).1, 0);
}

#[test]
fn checks_constraints_of_the_rule_15_3() {
	let rules = "\
@rewrite
layer Scale(x: [N, 4]; factor: float) -> (y: [N, 4]) {
    assert factor > 1.0, \"only enlarging\"
    y = x .* factor
}
";
	let model = "\
model M(x: [N, 4], z: [N, 3]) -> (a, b, c) {
    a = x .* 2.0
    b = x .* 0.5
    c = z .* 2.0
}
";
	// `b` fails the `assert`, `c` the declared shape
	let (dumped, replaced) = rewritten(model, rules);
	assert_eq!(replaced, 1, "{dumped}");
	assert!(dumped.contains("layer M/Scale = Scale(x=M/x; factor=2.0) -> M/Scale/y"), "{dumped}");
	assert!(dumped.contains("\n  op M/b = Mul"), "{dumped}");
	assert!(dumped.contains("\n  op M/c = Mul"), "{dumped}");
}

const GATE: &str = "\
@rewrite
layer Gate(x: [S...]) -> (y: [S...], g: [S...]) {
    g = sigmoid(x)
    y = x .* g
}
";

#[test]
fn matches_rules_with_several_outputs_15_3() {
	let model = "\
model M(x: [N, 4]) -> (y, t) {
    g = sigmoid(x)
    y = x .* g
    t = tanh(g)
}
";
	let (dumped, replaced) = rewritten(model, GATE);
	assert_eq!(replaced, 1, "{dumped}");
	assert!(
		dumped.contains("layer M/Gate = Gate(x=M/x) -> M/Gate/y, M/Gate/g @note(\"rewritten\")"),
		"{dumped}"
	);
}

#[test]
fn places_the_node_where_its_results_are_read_15_3() {
	// `t` reads `g` before `y` is computed: the node cannot stand both before `t` and after `y`
	let model = "\
model M(x: [N, 4]) -> (y, t) {
    g = sigmoid(x)
    t = tanh(g)
    y = x .* g
}
";
	assert_eq!(rewritten(model, GATE).1, 0);
}

#[test]
fn rules_build_on_other_rules_15_3() {
	let rules = "\
@rewrite
layer Swish(x: [S...]) -> (y: [S...]) {
    y = x .* sigmoid(x)
}

@rewrite
layer Block(x: [S...]) -> (y: [S...]) {
    y = tanh(Swish(x)) .+ x
}
";
	let model = "\
model M(x: [N, 4]) -> (y) {
    y = tanh(x .* sigmoid(x)) .+ x
}
";
	let (dumped, replaced) = rewritten(model, rules);
	assert_eq!(replaced, 2);
	let expected = "\
model M
  input M/x: [N, 4]
  layer M/Block = Block(x=M/x) -> M/Block/y @note(\"rewritten\") @collapsed
    layer M/Block/Swish = Swish(x=M/x) -> M/Block/Swish/y @note(\"rewritten\") @collapsed
      op M/Block/Swish/sigmoid = sigmoid(x=M/x) -> M/Block/Swish/sigmoid: [N, 4]
      op M/Block/Swish/y = Mul \".*\"(a=M/x, b=M/Block/Swish/sigmoid) -> M/Block/Swish/y: [N, 4]
    op M/Block/tanh = tanh(x=M/Block/Swish/y) -> M/Block/tanh: [N, 4]
    op M/Block/y = Add \".+\"(a=M/Block/tanh, b=M/x) -> M/Block/y: [N, 4]
  output y = M/Block/y: [N, 4]
";
	assert_eq!(dumped, expected);
}

#[test]
fn rewrites_inside_layer_bodies_and_keeps_shared_instances_15_3() {
	let rules = "\
import std.nn as nn

@rewrite
layer Proj(x: [B..., I]; out: int) -> (y: [B..., out]) {
    y = tanh(nn.Linear(x, out=out))
}
";
	let model = "\
import std.nn as nn

layer Inner(x: [N, 4]) -> (y) {
    y = tanh(nn.Linear(x, out=4))
}

model M(x: [N, 4]) -> (y) {
    let shared = nn.Linear(; out=4)
    h = Inner(x)
    y = tanh(shared(h))
}
";
	let (dumped, replaced) = rewritten(model, rules);
	// the call of the shared instance `shared` stays; member paths do not change
	assert_eq!(replaced, 1, "{dumped}");
	assert!(dumped.contains("    layer M/Inner/Proj = Proj(x=M/x; out=4)"), "{dumped}");
	assert!(
		dumped.contains("      param Inner/Linear.weight -> M/Inner/Proj/Linear/weight"),
		"{dumped}"
	);
}

#[test]
fn reports_rules_that_are_no_layers_15_3() {
	let rules = "\
@rewrite
op Fancy(x: [S...]) -> (y: [S...])
";
	let (_, replaced, codes, rendered) = run("model M(x: [N]) -> (y) {\n    y = x\n}\n", rules);
	assert_eq!(replaced, 0);
	assert_eq!(codes, [Code::RewriteNotLayer], "{rendered}");
	assert!(
		rendered.contains("error[E0117]: `@rewrite` needs a layer; `Fancy` is an `op`"),
		"{rendered}"
	);
}

#[test]
fn reports_constructs_patterns_cannot_match_15_3() {
	let rules = "\
@rewrite
layer Twice(x: [S...]) -> (y: [S...]) {
    y = x
    for i in 0:2 {
        y = tanh(y)
    }
}
";
	let (_, _, codes, rendered) = run("model M(x: [N]) -> (y) {\n    y = x\n}\n", rules);
	assert_eq!(codes, [Code::RewriteUnsupported], "{rendered}");
	assert!(
		rendered.contains("error[E0118]: rewrite rule `Twice` cannot match a loop"),
		"{rendered}"
	);
}

#[test]
fn warns_about_rule_files_without_rules_15_3() {
	let rules = "layer Plain(x) -> (y) {\n    y = tanh(x)\n}\n";
	let (_, _, codes, rendered) = run("model M(x: [N]) -> (y) {\n    y = x\n}\n", rules);
	assert_eq!(codes, [Code::NoRewriteRule], "{rendered}");
	assert!(
		rendered.contains("warning[W0012]: `rules.sinnd` defines no rewrite rule"),
		"{rendered}"
	);
}
