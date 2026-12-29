use super::super::testing::{definition, has_lines};

/// spec §2: the definition view shows every static branch with symbolic shapes.
#[test]
fn static_branches_are_lanes_2() {
	let chart = definition(
		"import std.nn\n\nlayer L(x: [N, D]; out: int, deep: bool) -> y {\n    param w: [D, out]\n    y = x * w\n    if deep {\n        y = ReLU(y)\n    } else {\n        y = Linear(y, out=out)\n    }\n}\n",
		"L",
	);
	has_lines(
		&chart,
		"chart L
		input L/x \"x\" () -> (x)
		param L/w \"w\" () -> (w)
		operator L/y \"*\" (a, b) -> ()
		if L/if \"if\"
		lane(0) L/if[0] \"deep\"
		op L/y#2 \"ReLU\" (x) -> ()
		lane(1) L/if[1] \"else\"
		op L/y#3 \"Linear\" (x) -> ()
		output L/output:y \"y\" (y) -> ()
		edge L/x.x -> L/y.a x: [N, D]
		edge L/w.w -> L/y.b w: [D, out]
		edge L/y -> L/y#2.x y: [N, out]
		edge L/y -> L/y#3.x y: [N, out]
		edge L/y#2 -> L/output:y.y y: [N, out]
		edge L/y#3 -> L/output:y.y y: [N, out]",
	);
	let item = chart.item(chart.find("L/y#3").unwrap()).unwrap();
	assert_eq!(item.tooltip, ["L/y#3", "Linear(out=out)"]);
}

/// spec §12.4, §12.5: a loop is drawn once; carried names give back-edges.
#[test]
fn loops_are_drawn_once_with_back_edges_12_4() {
	let chart = definition(
		"import std.nn\n\nlayer B(x: [N, D]) -> (y) {\n    y = x\n}\n\nlayer M(x: [N, 8]; depth: int) -> (y) {\n    for i in 0:depth {\n        x = B(x) .+ 1\n    }\n    y = x\n}\n",
		"M",
	);
	has_lines(
		&chart,
		"for(?) M/for \"for\" / \"i in 0:depth\" repeat=depth
		layer M/B \"B\" (x) -> () collapsed
		const M/Const \"1\" () -> ()
		operator M/x#2 \".+\" (a, b) -> ()
		edge M/x.x -> M/B.x x: [N, 8]
		edge M/B -> M/x#2.a
		edge M/Const -> M/x#2.b
		edge M/x#2 -> M/B.x x: [...] (back)
		edge M/x#2 -> M/output:y.y y: [...]",
	);
}

/// spec §12.6, §12.7: scanned elements come from the sequences; the `while` condition is a
/// back-edge to its frame.
#[test]
fn scan_and_while_12_6_12_7() {
	let chart = definition(
		"import std.nn\n\nmodel M(x: [N, T, 4], z: [N, T, 4]) -> (ys: [N, T, 4], h: [N, 4]) {\n    h = zeros([N, 4])\n    ys = scan (a, b) in (x, z), axis=1, reverse=true {\n        h = tanh(a .+ b .+ h)\n        yield h\n    }\n}\n",
		"M",
	);
	has_lines(
		&chart,
		"scan M/scan \"scan\" / \"(a, b) in (x, z), axis=1, reverse=true\"
		edge M/x.x -> M/Add.a a
		edge M/z.z -> M/Add.b b
		edge M/h -> M/Add#2.b h: [N, 4]
		edge M/h#2 -> M/Add#2.b h: [N, 4] (back)
		edge M/h#2 -> M/output:ys.ys ys: [N, T, 4]
		edge M/h#2 -> M/output:h.h h: [N, 4]",
	);
	let chart = definition(
		"model M(tok: [N, 1]) -> (seq: [N, _]) {\n    seq = tok\n    while !All(seq .== 0), max=4 {\n        seq = Concat(seq, tok, axis=1)\n    }\n}\n",
		"M",
	);
	has_lines(
		&chart,
		"while M/while \"while\" / \"!All(seq .== 0), max=4\"
		operator M/Not \"!\" (x) -> ()
		op M/seq#2 \"Concat\" (xs, xs) -> ()
		edge M/Not -> M/while (back)
		edge M/seq#2 -> M/Equal.a seq: [N, _] (back)",
	);
}

/// spec §12.3: `cond` lanes with the conditions as frame inputs.
#[test]
fn cond_lanes_12_3() {
	let chart = definition(
		"model M(x: [N, 4], c: []) -> (y) {\n    y = x\n    cond c {\n        y = abs(x)\n    }\n}\n",
		"M",
	);
	has_lines(
		&chart,
		"cond M/cond \"cond\" (c) -> ()
		lane(0) M/cond[0] \"c\"
		op M/y#2 \"abs\" (x) -> ()
		lane(1, pass-through) M/cond[1] \"pass-through\"
		edge M/c.c -> M/cond.c c: []
		edge M/y#2 -> M/output:y.y y: [N, 4]
		edge M/x.x -> M/output:y.y y: [N, 4]",
	);
}

/// spec §13: hidden statements pass values through, multi-node statements form clusters,
/// collapsed groups stand for their nodes.
#[test]
fn annotations_13() {
	let chart = definition(
		"import std.nn\n\nmodel M(x: [N, 8]) -> (y) {\n    @hidden h = Reshape(x, [N, 8])\n    @label(\"proj\") y = ReLU(Linear(h, out=4))\n    @collapsed group \"G\" {\n        y = y .* 2\n        y = ReLU(y)\n    }\n}\n",
		"M",
	);
	has_lines(
		&chart,
		"cluster M/@cluster \"proj\"
		op M/Linear \"Linear\" (x) -> ()
		op M/y \"ReLU\" (x) -> ()
		group M/G \"G\" collapsed
		edge M/x.x -> M/Linear.x h: [N, 8]
		edge M/y -> M/G y: [N, 4]
		edge M/G -> M/output:y.y y: [N, 4]",
	);
	assert!(chart.find("M/h").is_none());
	assert!(chart.item(chart.find("M/G").unwrap()).unwrap().children.is_empty());
}

/// spec §9.1: output selection and destructuring of multi-output calls.
#[test]
fn multi_output_calls_9_1() {
	let chart = definition(
		"import std.nn\n\nmodel M(x: [N, 4], h: [N, 8], c: [N, 8]) -> (h2, a, b) {\n    h2 = LSTMCell(x, h, c, hidden=8).h\n    (a, b) = Split(x, (1, 3), axis=1)\n}\n",
		"M",
	);
	has_lines(
		&chart,
		"op M/LSTMCell \"LSTMCell\" (x, h, c) -> (h, c)
		op M/Split \"Split\" (x) -> ()
		edge M/LSTMCell.h -> M/output:h2.h2 h2: [N, 8]
		edge M/Split -> M/output:a.a a: [N, 1]",
	);
}

/// spec §9.2, §9.3: `let` instances are shared; calls of layer hyper-parameters are layer nodes.
#[test]
fn shared_instances_and_layer_values_9_2() {
	let chart = definition(
		"import std.nn\n\nlayer L(x: [N, 4]; block: layer) -> (y) {\n    let lin = Linear(; out=4)\n    y = block(lin(x))\n}\n",
		"L",
	);
	has_lines(
		&chart,
		"op L/Linear \"Linear\" (x) -> () shared=lin
		layer L/y \"block\" () -> () collapsed",
	);
}

/// spec §14: a string after a statement documents its item.
#[test]
fn attribute_docstrings_14() {
	let chart = definition(
		"import std.nn\n\nlayer L(x: [N, 4]) -> (y) {\n    \"\"\"The layer.\"\"\"\n    y = ReLU(x)\n    \"Activation.\"\n}\n",
		"L",
	);
	assert_eq!(chart.doc.as_deref(), Some("The layer."));
	let item = chart.item(chart.find("L/y").unwrap()).unwrap();
	assert_eq!(item.tooltip, ["L/y", "ReLU", "Activation."]);
}

/// spec §12.5: a `for` over a tuple of tensors reads its elements from the tuple.
#[test]
fn for_over_tensor_tuples_reads_the_tuple_12_5() {
	let chart = definition(
		"import std.nn

layer L(x: [N, D]) -> (y) {
    hs = for i in 0:2 {
        x = ReLU(x)
        yield x
    }
    ys = for h in hs {
        yield ReLU(h)
    }
    y = Concat(ys..., axis=1)
}
",
		"L",
	);
	has_lines(&chart, "edge L/x#2 -> L/ReLU.x h");
}

/// spec §13: `@repeat(n)` shows the argument of the call, its default or the expression.
#[test]
fn repeat_annotations_show_the_argument_13() {
	let chart = definition(
		"import std.nn\n\n@repeat(heads)\nlayer H(x; heads: int = 4) -> (y) {\n    y = ReLU(x)\n}\n\nlayer L(x: [N, T, D]; h: int) -> (y) {\n    a = MultiHeadAttention(x, heads=h)\n    b = H(a)\n    c = H(b, heads=2 * h)\n    y = H(c, heads=1)\n}\n",
		"L",
	);
	let repeats: Vec<Option<String>> = ["L/a", "L/b", "L/c", "L/y"]
		.iter()
		.map(|id| chart.item(chart.find(id).expect(id)).unwrap().repeat.clone())
		.collect();
	assert_eq!(repeats, [Some("h".into()), Some("4".into()), Some("2 * h".into()), None]);
}

/// spec §13: `@dims(n)` evaluates with the symbolic shapes of the call; `?d` where the number of
/// dims is not known.
#[test]
fn dims_annotations_use_the_shapes_of_the_call_13() {
	let chart = definition(
		"import std.nn\n\nlayer L(x: [N, C, H, W], v: [N, C, S...]) -> (y, z) {\n    y = Conv(x, out=C, kernel=3)\n    z = MaxPool(v, kernel=2)\n}\n",
		"L",
	);
	let label = |id: &str| chart.item(chart.find(id).expect(id)).unwrap().label.clone();
	assert_eq!(label("L/y"), "Conv2d");
	assert_eq!(label("L/z"), "MaxPool?d");
}
