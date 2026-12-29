use super::super::ChartOptions;
use super::super::testing::{elaborated, has_lines};

const MLP: &str = "import std.nn\n\nlayer Block(x: [N, D]; out: int) -> (y) {\n    y = ReLU(Linear(x, out=out))\n}\n\nmodel M(x: [N, 16]) -> (y) {\n    h = Block(x, out=32)\n    y = Linear(h, out=10)\n}\n";

fn default_chart(text: &str) -> super::Chart {
	elaborated(text, ChartOptions::default())
}

#[test]
fn layer_calls_expand_to_containers_15_1() {
	let chart = default_chart(MLP);
	has_lines(
		&chart,
		"chart M
		input M/x \"x\" () -> (x)
		layer M/Block \"Block\" (x) -> ()
		op M/Block/Linear \"Linear\" (x) -> ()
		op M/Block/y \"ReLU\" (x) -> ()
		op M/y \"Linear\" (x) -> ()
		output M/output:y \"y\" (y) -> ()
		edge M/x.x -> M/Block/Linear.x x: [N, 16]
		edge M/Block/Linear -> M/Block/y.x: [N, 32]
		edge M/Block/y -> M/y.x y: [N, 32]
		edge M/y -> M/output:y.y y: [N, 10]",
	);
	let item = chart.item(chart.find("M/Block").unwrap()).unwrap();
	assert_eq!(item.tooltip, ["M/Block", "Block(out=32)"]);
}

#[test]
fn expansion_depth_collapses_layers() {
	let chart = elaborated(MLP, ChartOptions { expand: 0 });
	has_lines(
		&chart,
		"layer M/Block \"Block\" (x) -> () collapsed
		op M/y \"Linear\" (x) -> ()
		edge M/x.x -> M/Block.x x: [N, 16]
		edge M/Block -> M/y.x y: [N, 32]",
	);
	assert!(chart.find("M/Block/Linear").is_none());
	assert_eq!(chart.edges.len(), 3, "{}", chart.dump());
}

/// spec §13: `@collapsed`/`@expanded` take precedence over the expansion depth.
#[test]
fn collapsed_and_expanded_annotations_13() {
	let collapsed = MLP.replace("layer Block", "@collapsed\nlayer Block");
	has_lines(&default_chart(&collapsed), "layer M/Block \"Block\" (x) -> () collapsed");
	let expanded = MLP.replace("h = Block", "@expanded h = Block");
	let chart = elaborated(&expanded, ChartOptions { expand: 0 });
	has_lines(&chart, "layer M/Block \"Block\" (x) -> ()\nop M/Block/Linear \"Linear\" (x) -> ()");
}

/// spec §15.1: a `for` is a frame `× n`; carried values give back-edges, also into the node that
/// makes them (`x = x + ...`).
#[test]
fn for_folds_with_back_edges_15_1() {
	let chart = default_chart(
		"import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    for i in 0:3 {\n        x = x + ReLU(x)\n    }\n    y = ReLU(x)\n}\n",
	);
	has_lines(
		&chart,
		"for(3) M/for \"for\" repeat=3
		op M/for[0]/ReLU \"ReLU\" (x) -> ()
		operator M/for[0]/x \"+\" (a, b) -> ()
		op M/y \"ReLU\" (x) -> ()
		edge M/x.x -> M/for[0]/ReLU.x x: [N, 8]
		edge M/x.x -> M/for[0]/x.a x: [N, 8]
		edge M/for[0]/ReLU -> M/for[0]/x.b: [N, 8]
		edge M/for[0]/x -> M/for[0]/ReLU.x x: [N, 8] (back)
		edge M/for[0]/x -> M/for[0]/x.a x: [N, 8] (back)
		edge M/for[0]/x -> M/y.x x: [N, 8]",
	);
	assert!(chart.find("M/for[1]/ReLU").is_none());
}

/// spec §13: `@unroll` draws every iteration; so do iterations of different structure.
#[test]
fn unrolled_for_shows_iterations_13() {
	let text = "import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    @unroll for i in 0:2 {\n        x = ReLU(x)\n    }\n    y = x\n}\n";
	has_lines(
		&default_chart(text),
		"for(2, unrolled) M/for \"for\"
		iteration(0) M/for[0] \"[0]\"
		op M/for[0]/x \"ReLU\" (x) -> ()
		iteration(1) M/for[1] \"[1]\"
		op M/for[1]/x \"ReLU\" (x) -> ()
		edge M/for[0]/x -> M/for[1]/x.x x: [N, 8]
		edge M/for[1]/x -> M/output:y.y x: [N, 8]",
	);
	let uneven = "import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    for i in 0:2 {\n        if i == 0 {\n            x = ReLU(x)\n        }\n    }\n    y = x\n}\n";
	has_lines(&default_chart(uneven), "for(2, unrolled) M/for \"for\"");
}

/// spec §12.6: carried values of `scan` give back-edges; outputs come from the body.
#[test]
fn scan_frames_carry_values_12_6() {
	let chart = default_chart(
		"import std.nn\n\nmodel M(x: [N, T, 4], z: [N, T, 4]) -> (ys: [N, T, 4], h: [N, 4]) {\n    h = zeros([N, 4])\n    ys = scan (a, b) in (x, z), axis=1, reverse=true {\n        h = tanh(a .+ b .+ h)\n        yield h\n    }\n}\n",
	);
	has_lines(
		&chart,
		"scan M/scan \"scan\" / \"axis=1, reverse=true\" (a, b, h) -> (h, ys)
		operator M/scan/Add \".+\" (a, b) -> ()
		edge M/x.x -> M/scan/Add.a a: [N, 4]
		edge M/h -> M/scan/Add#2.b h: [N, 4]
		edge M/scan/h#2 -> M/scan/Add#2.b h: [N, 4] (back)
		edge M/scan/h#2 -> M/output:ys.ys ys: [N, T, 4]
		edge M/scan/h#2 -> M/output:h.h h: [N, 4]",
	);
}

/// spec §12.7: the condition of `while` is a back-edge to the frame.
#[test]
fn while_conditions_are_back_edges_12_7() {
	let chart = default_chart(
		"model M(tok: [N, 1]) -> (seq: [N, _]) {\n    seq = tok\n    while !All(seq .== 0), max=4 {\n        seq = Concat(seq, tok, axis=1)\n    }\n}\n",
	);
	has_lines(
		&chart,
		"while M/while \"while\" / \"max=4\" (seq) -> (seq)
		const M/while/Const \"0\" () -> ()
		operator M/while/Not \"!\" (x) -> ()
		edge M/while/Not -> M/while: [] (back)
		edge M/tok.tok -> M/while/Equal.a seq: [N, _]
		edge M/while/seq#2 -> M/while/Equal.a seq: [N, _] (back)
		edge M/while/seq#2 -> M/output:seq.seq seq: [N, _]",
	);
}

/// spec §12.3: one lane per branch, a pass-through lane without `else`.
#[test]
fn cond_lanes_12_3() {
	let chart = default_chart(
		"model M(x: [N, 4], c: []) -> (y) {\n    y = x\n    cond c {\n        y = abs(x)\n    }\n}\n",
	);
	has_lines(
		&chart,
		"cond M/cond \"cond\" (condition) -> (y)
		lane(0) M/cond[0] \"c\"
		op M/cond[0]/y \"abs\" (x) -> ()
		lane(1, pass-through) M/cond[1] \"pass-through\"
		edge M/c.c -> M/cond.condition c: []
		edge M/x.x -> M/output:y.y y: [N, 4]
		edge M/cond[0]/y -> M/output:y.y y: [N, 4]",
	);
}

/// spec §13: `@hidden` passes values through, a multi-node statement forms a cluster.
#[test]
fn hidden_label_note_color_and_groups_13() {
	let chart = default_chart(
		"import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    @hidden h = Reshape(x, [N, 8])\n    @label(\"proj\") @note(\"fused\") y = ReLU(Linear(h, out=4))\n    group \"G\" {\n        @color(\"#f00\") y = y .* 2\n    }\n}\n",
	);
	has_lines(
		&chart,
		"cluster M/@cluster \"proj\" note=\"fused\"
		op M/Linear \"Linear\" (x) -> ()
		op M/y \"ReLU\" (x) -> ()
		group M/G \"G\"
		cluster M/G/@cluster#2 \"\" color=\"#f00\"
		const M/G/Const \"2\" () -> ()
		operator M/G/y#2 \".*\" (a, b) -> ()
		edge M/x.x -> M/Linear.x h: [N, 8]",
	);
	assert!(chart.find("M/h").is_none());
	// a label of a node keeps the op name as subtitle
	let labeled = default_chart(
		"import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    @label(\"act\") y = ReLU(x)\n}\n",
	);
	has_lines(&labeled, "op M/y \"act\" / \"ReLU\" (x) -> ()");
}

/// spec §15.1: parameters of op calls are no nodes; a `param` read in a body is one.
#[test]
fn params_read_as_tensors_are_nodes_15_1() {
	let chart = default_chart(
		"import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    @init(:zeros) param w: [8, 4]\n    y = Linear(x * w, out=2)\n}\n",
	);
	has_lines(
		&chart,
		"param M/w \"w\" () -> (w)
		operator M/MatMul \"*\" (a, b) -> ()
		edge M/w.w -> M/MatMul.b w: [8, 4]",
	);
	assert!(chart.find("M/y/weight").is_none(), "{}", chart.dump());
}

/// spec §9.2: calls of a `let` instance share its identity.
#[test]
fn shared_instances_get_badges_9_2() {
	let chart = default_chart(
		"import std.nn\n\nmodel M(x: [N, 4]) -> (y) {\n    let lin = Linear(; out=4)\n    y = lin(lin(x))\n}\n",
	);
	has_lines(
		&chart,
		"op M/lin \"Linear\" (x) -> () shared=lin
		op M/y \"Linear\" (x) -> () shared=lin",
	);
}

/// spec §8.5: operators show their symbol as written; scalars become constants.
#[test]
fn operators_show_their_symbols_8_5() {
	let chart =
		default_chart("model M(a: [N, 4], b: [N, 4]) -> (y) {\n    y = √(a ⊙ b) .+ 0.5\n}\n");
	has_lines(
		&chart,
		"operator M/Mul \"⊙\" (a, b) -> ()
		operator M/sqrt \"√\" (x) -> ()
		const M/Const \"0.5\" () -> ()
		operator M/y \".+\" (a, b) -> ()",
	);
}

#[test]
fn charts_are_deterministic() {
	let text = "import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    for i in 0:3 {\n        x = x + ReLU(x)\n    }\n    y = ReLU(x)\n}\n";
	assert_eq!(default_chart(text), default_chart(text));
}

/// spec §11: index labels show the slices.
#[test]
fn index_labels_11() {
	let chart = default_chart(
		"model M(x: [N, T, 8]) -> (y) {
    y = x[:, 1:end, 0:T - 1:8]
}
",
	);
	has_lines(&chart, "index M/y \"[:, 1:end, 0:(T - 1):8]\" (x) -> ()");
}

/// spec §12.4: a collapsed layer call in a folded loop carries its value back to itself.
#[test]
fn collapsed_layers_in_loops_get_self_back_edges_12_4() {
	let text = MLP.replace(
		"    h = Block(x, out=32)\n",
		"    h = x\n    for i in 0:2 {\n        h = Block(h, out=16)\n    }\n",
	);
	let chart = elaborated(&text, ChartOptions { expand: 0 });
	has_lines(&chart, "edge M/for[0]/Block -> M/for[0]/Block.x y: [N, 16] (back)");
}

/// spec §13: `@repeat(n)` labels a call `× n`, evaluated per call, and not for `n` = 1.
#[test]
fn repeat_annotations_count_per_call_13() {
	let text = "import std.nn\n\n@repeat(heads * 2)\nlayer Pair(x; heads: int) -> (y) {\n    y = ReLU(x)\n}\n\nmodel M(x: [N, T, 64]) -> (y, z) {\n    y = MultiHeadAttention(x, heads=16)\n    z = Pair(ScaledDotProductAttention(x, x, x), heads=1) .+ Pair(x, heads=3)\n}\n";
	let chart = default_chart(text);
	let repeat = |id: &str| chart.item(chart.find(id).expect(id)).unwrap().repeat.clone();
	assert_eq!(repeat("M/MultiHeadAttention").as_deref(), Some("16"));
	assert_eq!(repeat("M/MultiHeadAttention/a").as_deref(), Some("16"));
	assert_eq!(repeat("M/ScaledDotProductAttention"), None);
	assert_eq!(repeat("M/Pair").as_deref(), Some("2"));
	assert_eq!(repeat("M/Pair#2").as_deref(), Some("6"));
	assert!(!chart.item(chart.find("M/MultiHeadAttention").unwrap()).unwrap().has_deck());
}

/// spec §13: `@dims(n)` appends the number of dims of each call to the label, for ops and layers.
#[test]
fn dims_annotations_label_each_call_13() {
	let text = "import std.nn\n\n@dims(len(S))\nlayer Smooth(x: [N, C, S...]) -> (y) {\n    y = AvgPool(x, kernel=3, stride=1, pad=1)\n}\n\nmodel M(a: [1, 3, 16], b: [1, 3, 8, 8], c: [1, 3, 4, 4, 4]) -> (x, y, z) {\n    x = Conv(a, out=4, kernel=3)\n    y = MaxPool(Smooth(b), kernel=2)\n    z = GlobalAvgPool(c)\n}\n";
	let chart = default_chart(text);
	let label = |id: &str| chart.item(chart.find(id).expect(id)).unwrap().label.clone();
	assert_eq!(label("M/x"), "Conv1d");
	assert_eq!(label("M/Smooth"), "Smooth2d");
	assert_eq!(label("M/Smooth/y"), "AvgPool2d");
	assert_eq!(label("M/y"), "MaxPool2d");
	assert_eq!(label("M/z"), "GlobalAvgPool3d");
}
