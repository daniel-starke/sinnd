//! Unit tests of the static semantics: rules of the spec sections named in the test names, each
//! with accepted and rejected inputs.

use super::*;
use crate::diag::{Code, render_all};
use crate::modules::{MemoryLoader, StdModule, load_program};
use crate::source::SourceMap;
use crate::testing::{Lcg, random_iterations};

/// Loads `text` as root file (with `extra` files) and checks it; returns the codes and the
/// rendered diagnostics.
fn check_files(text: &str, extra: &[(&str, &str)]) -> (Vec<Code>, String, Semantics) {
	let mut loader = MemoryLoader::new();
	for (path, content) in extra {
		loader.insert(path, *content);
	}
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let program =
		load_program("t.sinnd", text.as_bytes().to_vec(), &mut loader, &mut map, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "load errors:\n{}", render_all(&map, &diagnostics));
	let semantics = check_program(&program, &mut diagnostics);
	let codes = diagnostics.items().iter().map(|d| d.code).collect();
	(codes, render_all(&map, &diagnostics), semantics)
}

fn codes(text: &str) -> Vec<Code> {
	check_files(text, &[]).0
}

#[track_caller]
fn accepts(text: &str) {
	let (codes, rendered, _) = check_files(text, &[]);
	assert!(codes.is_empty(), "unexpected diagnostics:\n{rendered}");
}

#[track_caller]
fn rejects(text: &str, code: Code) {
	let (codes, rendered, _) = check_files(text, &[]);
	assert!(codes.contains(&code), "expected {code}, got:\n{rendered}");
}

/// Wraps statements into a layer with inputs `x`, `z` and a few hyper-parameters.
fn body(statements: &str) -> String {
	let indented: String = statements.lines().map(|line| format!("    {line}\n")).collect();
	format!(
		"import std.nn\n\nlayer T(x: [N, D], z: [N, D]; n: int = 2, flag: bool = true) -> y {{\n{indented}}}\n"
	)
}

#[test]
fn implicit_conversions_5_2() {
	accepts(&body("y = Conv(x, out=8, kernel=3)\ny = LayerNorm(y, eps=1)\ny = Sum(y, axes=-1)"));
	rejects(&body("y = Linear(x, out=2.0)"), Code::TypeMismatch);
	rejects(&body("y = Pad(x, pads=(1, 1), mode=:bilinear)"), Code::TypeMismatch);
	rejects(&body("y = Pad(x, pads=(1, 1), mode=\"edge\")"), Code::TypeMismatch);
	rejects("op F(x; k: (int, int) = (1, 2, 3)) -> y\n", Code::TypeMismatch);
	accepts("op F(x; v: array = ((1, 0.5), (0, 1))) -> y\n");
	rejects("op F(x; v: array = ((1, 0), (1,))) -> y\n", Code::TypeMismatch);
}

#[test]
fn static_scalars_are_constant_tensor_inputs_6_1() {
	accepts(&body("y = max(x, 0)\ny = Where(y .> 0, y, 0.0)"));
	rejects(&body("y = Where(x, x, (1, 2))"), Code::ExpectedTensor);
	rejects(&body("y = Identity(Linear)"), Code::ExpectedTensor);
}

#[test]
fn math_functions_dispatch_by_kind_6_4() {
	accepts(&body(
		"let a = max(2, n)\nparam w: [a, abs(-3)]\nlet r = sqrt(4) * 2.0\ny = x .* w[0]",
	));
	accepts(&body("y = sqrt(x) + sqrt(z)"));
	accepts(&body("param w: [ceil(2.5), round(n / 3.0)]\ny = floor(x) .+ sign(z)"));
	rejects(&body("let a = max(2, 3, 4)\ny = x"), Code::TooManyArguments);
	rejects(&body("let r = sqrt(4)\nparam w: [r]\ny = x"), Code::TypeMismatch);
}

#[test]
fn one_namespace_and_immutable_statics_6_1() {
	rejects(&body("let x = 3\ny = z"), Code::KindClash);
	rejects(&body("n = x\ny = x"), Code::KindClash);
	rejects(&body("N = x\ny = x"), Code::KindClash);
	rejects(&body("let n = 3\ny = x"), Code::ImmutableRebinding);
	rejects(&body("for i in 0:2 {\n    let i = 1\n}\ny = x"), Code::ImmutableRebinding);
	rejects(&body("for v in (x, z) {\n    v = Identity(v)\n}\ny = x"), Code::ImmutableRebinding);
	rejects(
		&body("let i = 0\nfor i in 0:2 {\n    x = Identity(x)\n}\ny = x"),
		Code::ImmutableRebinding,
	);
	rejects(&body("let m = Identity(x)\ny = x"), Code::ExpectedStatic);
	rejects(&body("y = 0.5"), Code::ExpectedTensor);
	rejects(&body("y = ReLU"), Code::ExpectedTensor);
}

#[test]
fn rebinding_gives_stable_ids_6_2() {
	let text = "layer A(x) -> y {\n    x = Identity(x)\n    x = Identity(x)\n    param w: [2]\n    y = x .* w\n}\n";
	let (codes, rendered, semantics) = check_files(text, &[]);
	assert!(codes.is_empty(), "{rendered}");
	let info = semantics.definitions.values().next().unwrap();
	let ids: Vec<&str> = info.bindings.iter().map(|binding| binding.id.as_str()).collect();
	assert_eq!(ids, ["x", "x#2", "x#3", "w", "y"]);
}

#[test]
fn signature_order_and_names_5_1() {
	rejects("op F(xs..., y) -> z\n", Code::InputOrder);
	rejects("op F(xs... = nothing) -> z\n", Code::InputOrder);
	rejects("op F(a = nothing, b) -> z\n", Code::InputOrder);
	accepts("op F(a, b = nothing, cs...) -> z\n");
	rejects("op F(x; x: int) -> y\n", Code::DuplicateSignatureName);
	rejects("op F(x; n: int) -> (y, y)\n", Code::DuplicateSignatureName);
	rejects("op F(x; n: int) -> n\n", Code::DuplicateSignatureName);
	accepts("op F(h, c) -> (h, c)\n");
	rejects("op F(x; a: int = a) -> y\n", Code::ForwardDefault);
	accepts("op F(x: [N, D]; a: int = 4D, b: int = a + 1) -> y\n");
	rejects("op F(x; a: int = x) -> y\n", Code::ExpectedStatic);
	rejects("op F(x; eps: float = \"1\") -> y\n", Code::TypeMismatch);
}

#[test]
fn input_shapes_bind_symbols_7_2() {
	accepts("op F(x: [N, dim], w: [dim, N]; dim: int) -> (y: [N, 2dim])\n");
	accepts("op F(x: [B..., D], s: [B...]) -> (y: [B..., D])\n");
	rejects("op F(x: [N, 2C]) -> y\n", Code::UnknownName);
	rejects("op F(x: [N, use_bias]; use_bias: bool) -> y\n", Code::HParamNotDim);
	accepts("op F(x: [s...]; s: shape) -> y\n");
	rejects("op F(a: [S...], b: [S]) -> y\n", Code::TypeMismatch);
	rejects("op F(x: [N, x]) -> y\n", Code::KindClash);
	rejects("op F(x) -> (y: [M])\n", Code::UnknownName);
}

#[test]
fn op_bodies_describe_interfaces_5_3() {
	accepts(
		"op F(x: [S...]) -> (y: [R...]) {\n    let R = for d in S {\n        yield 2d\n    }\n}\n",
	);
	rejects("op F(x) -> y {\n    group \"g\" {\n    }\n}\n", Code::OpBodyStatement);
	rejects("op F(x) -> y {\n    for i in 0:2 {\n    }\n}\n", Code::OpBodyStatement);
	rejects("op F(x) -> y {\n    z: [2]\n}\n", Code::InvalidShapeDeclaration);
	accepts("op F(x: [N]) -> y {\n    y: [N, 2]\n}\n");
	rejects("op F(x) -> y {\n    y: (1,)\n}\n", Code::VariadicOutputShapes);
	rejects("op F(x) -> (ys..., zs...) {\n    zs: ()\n}\n", Code::MisplacedVariadicOutput);
	rejects("op F(x) -> (ys..., y) {\n    ys: ()\n}\n", Code::MisplacedVariadicOutput);
}

#[test]
fn outputs_are_bound_in_the_body_5_1() {
	rejects("layer F(x) -> y {\n    if true {\n        y = x\n    }\n}\n", Code::OutputNotBound);
	accepts("layer F(x) -> (y: [N]) {\n    let N = 3\n    y = x\n}\n");
	accepts("layer F(x) -> w {\n    param w: [2]\n}\n");
}

#[test]
fn operators_dispatch_by_kind_8_1() {
	accepts(&body("y = x * 2 + 1\ny = 2 * y - z\ny = y / 2\ny = y ./ z .^ 2\ny = -y'"));
	rejects(&body("y = 2 / x"), Code::TensorDivision);
	rejects(&body("y = x % 2"), Code::StaticOnlyOperator);
	rejects(&body("y = x ÷ 2"), Code::StaticOnlyOperator);
	rejects(&body("let a = 2 .+ 3\ny = x"), Code::DottedStaticOperands);
	rejects(&body("y = x .+ (1, 2)"), Code::InvalidOperands);
	rejects(&body("let a = \"s\" * 2\ny = x"), Code::InvalidOperands);
	rejects(&body("let t = (1, 2)'\ny = x"), Code::ExpectedTensor);
}

#[test]
fn comparisons_and_logic_8_2() {
	accepts(&body("y = Where((x .== 1) .| !(z .≤ 0), x, z)\nlet b = n == 2 && !flag || n ≥ 1"));
	rejects(&body("y = Where(x == z, x, z)"), Code::StaticOnlyOperator);
	rejects(&body("y = Where(x .> 0 && z .> 0, x, z)"), Code::StaticOnlyOperator);
	rejects(&body("let b = n && flag\ny = x"), Code::InvalidOperands);
	rejects(&body("let b = :a < :b\ny = x"), Code::InvalidOperands);
	accepts(&body("let b = :a == :b\ny = x"));
}

#[test]
fn call_binding_9_1() {
	accepts(&body("y = Reshape(x, [N, D])\ny = Concat(y, z, axis=1)\ny = Linear(y; out=D)"));
	accepts(&body("y = ScaledDotProductAttention(x, z, z, mask=x, heads=2)"));
	accepts(&body("h = zeros([N, D])\nm = CausalMask(4)\ny = full([N], false)"));
	rejects(&body("y = Concat(x, z, 1)"), Code::MissingArgument);
	rejects(&body("y = Linear(x, out=2, group=1)"), Code::UnknownArgument);
	rejects(&body("y = Linear(x, 2, true, 3)"), Code::TooManyArguments);
	rejects(&body("y = Linear(out=2)"), Code::MissingArgument);
	rejects(&body("y = Linear(x, out=x)"), Code::ExpectedStatic);
	rejects(&body("y = Linear(x, x=z, out=2)"), Code::DuplicateArgument);
	accepts(&body(
		"(a, b) = Split(x, (2, 2), axis=1)\nparts = Split(x, (1, 3), axis=1)\ny = Concat(parts..., axis=1)",
	));
	rejects(&body("y = Concat(n..., axis=0)"), Code::InvalidSplat);
}

#[test]
fn multi_output_results_9_1() {
	let cell = "h = x\nc = z\n";
	accepts(&body(&format!("{cell}(h, c) = LSTMCell(x, h, c)\ny = LSTMCell(x, h, c).h")));
	accepts(&body(&format!("{cell}(_, c) = LSTMCell(x, h, c)\ny = c")));
	rejects(&body(&format!("{cell}y = LSTMCell(x, h, c) + x")), Code::MultiOutputValue);
	rejects(&body(&format!("{cell}(a, b) = Identity(x)\ny = a")), Code::DestructuringMismatch);
	rejects(&body(&format!("{cell}y = LSTMCell(x, h, c).o")), Code::UnknownOutput);
}

#[test]
fn layer_values_9_2_9_3() {
	accepts(&body(
		"let act = LeakyReLU(; slope=0.1)\ny = act(x)\ny = MLP(y, act=act)\ny = MLP(y, act=SiLU)",
	));
	accepts(&body("let lin = Linear(; out=D)\ny = lin(x)\ny = Linear(; out=D)(y)"));
	rejects(&body("y = MLP(x, act=Linear)"), Code::MissingArgument);
	rejects(&body("y = MLP(x, act=3)"), Code::TypeMismatch);
	rejects(&body("y = Linear(x, out=ReLU)"), Code::TypeMismatch);
	rejects(&body("let lin = Linear(; x=z, out=2)\ny = x"), Code::LayerValueArgument);
	rejects(&body("let lin = Linear(; out=2)\ny = lin(x; out=3)"), Code::LayerValueArgument);
	rejects(&body("let lin = Linear(; out=2)\ny = lin(x, z)"), Code::TooManyArguments);
	// the definition behind a `layer` hyper-parameter is chosen by the caller
	accepts("import std.nn\n\nlayer F(x; act: layer = ReLU) -> y {\n    y = act(x, slope=2)\n}\n");
	accepts("import std.nn\n\nlayer F(x; act: layer = ReLU) -> y {\n    y = act(x)\n}\n");
	rejects(&body("let k = n\ny = k(x)"), Code::NotCallable);
}

#[test]
fn member_paths_9_2() {
	let layers = "layer Inner(x) -> y {\n    param w: [4]\n    y = x .* w\n}\n\nlayer Outer(x) -> y {\n    let inner = Inner(;)\n    y = inner(x)\n}\n\n";
	let model = |statements: &str| {
		let indented: String = statements.lines().map(|line| format!("    {line}\n")).collect();
		format!("{layers}model M(x) -> y {{\n{indented}}}\n")
	};
	accepts(&model("let outer = Outer(;)\ny = outer(x) .+ outer.inner.w"));
	accepts(&model(
		"let blocks = for i in 0:3 {\n    yield Inner(;)\n}\nfor i in 0:3 {\n    x = blocks[i](x)\n}\ny = x .+ blocks[1].w",
	));
	rejects(&model("let outer = Outer(;)\ny = outer.inner"), Code::InvalidMemberPath);
	rejects(&model("let outer = Outer(;)\ny = outer.inner.v"), Code::InvalidMemberPath);
	rejects(&model("y = x.w"), Code::InvalidMemberPath);
	rejects(&model("y = Inner.w"), Code::InvalidMemberPath);
	rejects(&model("y = Inner(; ).w"), Code::InvalidMemberPath);
	rejects(
		&model("let blocks = for i in 0:3 {\n    yield Inner(;)\n}\ny = blocks.w"),
		Code::InvalidMemberPath,
	);
}

#[test]
fn params_belong_to_the_body_10() {
	accepts(&body(
		"if flag {\n    param w: [D]\n    x = x .* w\n}\ngroup \"g\" {\n    state s: [D]\n}\ny = x .+ s",
	));
	rejects(
		&body("cond Any(x) {\n    param w: [D]\n    y = x .* w\n} else {\n    y = x\n}"),
		Code::MisplacedParam,
	);
	rejects(
		&body("ys = scan r in x {\n    param w: [D]\n    yield r .* w\n}\ny = x"),
		Code::MisplacedParam,
	);
	rejects(&body("param x: [D]\ny = x"), Code::DuplicateMember);
}

#[test]
fn indexing_11() {
	accepts(&body(
		"y = x[:, 1:end] .+ z[..., -1]\nlet t = (1, 2.0)\nlet a = t[-1] * 2.0\nlet s = [N, D][1:end]\ny = y[0:2:N]",
	));
	rejects(&body("let t = (1, 2)\nlet a = t[:]\ny = x"), Code::InvalidIndex);
	rejects(&body("let a = n[0]\ny = x"), Code::InvalidIndex);
	rejects(&body("y = x[z]"), Code::ExpectedStatic);
	rejects(&body("y = x[1.5]"), Code::TypeMismatch);
	rejects(&body("let e = end + 1\ny = x"), Code::MisplacedPlaceholder);
	rejects(&body("y = _"), Code::MisplacedPlaceholder);
}

#[test]
fn branch_scoping_12_3() {
	accepts(&body(
		"if flag {\n    h = x\n} else if n > 2 {\n    h = z\n} else {\n    h = -x\n}\ny = h",
	));
	accepts(&body("h = x\nif flag {\n    h = z\n}\ny = h"));
	accepts(&body("cond Any(x) {\n    h = x\n} else {\n    h = z\n}\ny = h"));
	rejects(&body("if x {\n    y = x\n} else {\n    y = z\n}"), Code::ExpectedStatic);
	rejects(&body("cond flag {\n    y = x\n} else {\n    y = z\n}"), Code::ExpectedTensor);
	rejects(&body("if n {\n    y = x\n} else {\n    y = z\n}"), Code::TypeMismatch);
	rejects(&body("if flag {\n    h = x\n}\ny = h"), Code::UnknownName);
	accepts(&body(
		"if flag {\n    let k = 1\n} else {\n    let k = 2\n}\nparam w: [k]\ny = x .* w",
	));
}

#[test]
fn loops_carry_and_yield_12_4() {
	accepts(&body("for i in 0:n {\n    x = Identity(x)\n}\ny = x"));
	accepts(&body(
		"feats = for w in (8, 16) {\n    x = Linear(x, out=w)\n    yield x\n}\ny = Concat(feats..., axis=1)",
	));
	accepts(&body("let ws = for i in 0:3 {\n    yield 2^i\n}\nparam w: [ws[0]]\ny = x"));
	accepts(&body("ys = for i in 0:2 {\n    group \"g\" {\n        yield x\n    }\n}\ny = x"));
	rejects(&body("for i in 0:2 {\n    h = Identity(x)\n}\ny = h"), Code::UnknownName);
	rejects(&body("ys = for i in 0:2 {\n    yield x\n    yield z\n}\ny = x"), Code::MisplacedYield);
	rejects(&body("yield x\ny = x"), Code::MisplacedYield);
	rejects(&body("ys = for i in 0:2 {\n    x = Identity(x)\n}\ny = x"), Code::LoopResult);
	rejects(&body("let ys = for i in 0:2 {\n    yield x\n}\ny = x"), Code::ExpectedStatic);
	rejects(&body("ys = for i in 0:2 {\n    yield i\n}\ny = x"), Code::ExpectedTensor);
	rejects(&body("for i in n {\n    x = Identity(x)\n}\ny = x"), Code::TypeMismatch);
	rejects(&body("for i in x {\n    x = Identity(x)\n}\ny = x"), Code::TypeMismatch);
}

#[test]
fn for_iterates_ranges_tuples_and_zips_12_5() {
	accepts(&body(
		"for (w, s) in zip((8, 16), (1, 2)) {\n    x = Linear(x, out=w * s)\n}\nfor (i, v) in enumerate((x, z)) {\n    x = x .+ v * i\n}\ny = x",
	));
	rejects(
		&body("for (a, b, c) in zip((1, 2), (3, 4)) {\n    x = Identity(x)\n}\ny = x"),
		Code::DestructuringMismatch,
	);
	rejects(&body("for v in (x, 1) {\n    x = Identity(x)\n}\ny = x"), Code::MixedTuple);
}

#[test]
fn scan_and_while_12_6_12_7() {
	accepts(&body(
		"h = x[:, 0]\nys = scan (a, b) in (x, z), axis=1, reverse=true {\n    h = h .+ a .* b\n    yield h\n}\ny = ys",
	));
	accepts(&body(
		"done = x .> 0\nys = while !All(done), max=n, axis=1 {\n    done = done .| (x .> 1)\n    yield x\n}\ny = ys",
	));
	rejects(&body("ys = scan r in n {\n    yield r\n}\ny = x"), Code::ExpectedTensor);
	rejects(&body("ys = scan r in x, axis=flag {\n    yield r\n}\ny = ys"), Code::TypeMismatch);
	rejects(
		&body("ys = scan r in x, axis=1, axis=2 {\n    yield r\n}\ny = ys"),
		Code::InvalidLoopOption,
	);
	rejects(
		&body("ys = while flag {\n    x = Identity(x)\n    yield x\n}\ny = ys"),
		Code::ExpectedTensor,
	);
	rejects(&body("ys = scan r in x {\n    yield n\n}\ny = ys"), Code::ExpectedTensor);
}

#[test]
fn asserts_and_shape_assertions_12_9() {
	accepts(&body("assert D % n == 0, \"n must divide D\"\nx: [N, D]\ny = x"));
	rejects(&body("assert x\ny = x"), Code::ExpectedStatic);
	rejects(&body("assert n\ny = x"), Code::TypeMismatch);
	rejects(&body("n: [2]\ny = x"), Code::InvalidShapeDeclaration);
	rejects(&body("h: [N, D] = Identity(x)\ny = h[0, z]"), Code::ExpectedStatic);
	rejects(&body("y: [N, 1.5] = Identity(x)"), Code::TypeMismatch);
	rejects(&body("y: [N, x] = Identity(x)"), Code::ExpectedStatic);
}

#[test]
fn docstrings_14() {
	accepts(
		"layer F(x) -> y {\n    \"\"\"Doc.\"\"\"\n    param w: [2]\n    \"Weights.\"\n    let k = 2\n    \"Size.\"\n    y = x .* w\n    \"Output.\"\n}\n",
	);
	rejects("layer F(x) -> y {\n    y = x\n    \"One.\"\n    \"Two.\"\n}\n", Code::StrayString);
	rejects(
		"layer F(x) -> y {\n    group \"g\" {\n        \"Not a docstring.\"\n    }\n    y = x\n}\n",
		Code::StrayString,
	);
}

#[test]
fn qualified_and_ambiguous_names_4() {
	accepts(
		"import std.nn as nn\n\nlayer F(x) -> y {\n    y = nn.Linear(x, out=2)\n    y = nn.ReLU(y)\n}\n",
	);
	rejects(
		"import std.nn as nn\n\nlayer F(x) -> y {\n    y = nn.Nope(x)\n}\n",
		Code::UnknownImportedName,
	);
	let lib = ("lib.sinnd", "layer _Hidden(x) -> y {\n    y = x\n}\n");
	let text = "import \"lib.sinnd\" as lib\n\nlayer F(x) -> y {\n    y = lib._Hidden(x)\n}\n";
	assert!(check_files(text, &[lib]).0.contains(&Code::PrivateImportedName));
	rejects(
		"import std.nn as nn\n\nlayer F(x) -> y {\n    let a = nn\n    y = x\n}\n",
		Code::NotAValue,
	);
	rejects("layer F(x) -> y {\n    y = Linear(x, out=2)\n}\n", Code::UnknownName);
}

#[test]
fn builtins_rank_like_std_core_4_6_4() {
	let text = "layer len(x) -> y {\n    y = x\n}\n\nlayer F(x) -> y {\n    y = len(x)\n}\n";
	assert_eq!(codes(text), [Code::ShadowedImport]);
	accepts("op F(x; size: (int, int)) -> (y: [size[0]])\n");
	accepts("op F(x) -> y {\n    let i = -inf\n}\n");
	rejects("op F(x) -> y {\n    let i = inf(1)\n}\n", Code::NotCallable);
	rejects(&body("let k = len(x)\ny = x"), Code::TypeMismatch);
	rejects(&body("let k = ifelse(flag, x, z)\ny = x"), Code::ExpectedStatic);
	rejects(&body("let k = sum(x)\ny = x"), Code::TypeMismatch);
	rejects(&body("let k = len(a=1)\ny = x"), Code::UnknownArgument);
	rejects(&body("let k = size(x)\ny = x"), Code::MissingArgument);
	accepts(&body(
		"let k = size(x, 1) + len((1, 2)) + prod([N, D]) + cdiv(n, 2)\nlet s = broadcast([N, 1], [D])\nlet r = remove(fill([N, _], 2), -1)\nlet q = known([_, k])\ny = Reshape(x, [s..., r..., q...])",
	));
}

#[test]
fn annotation_arguments_see_the_body_interop_2_2() {
	accepts(
		"@onnx_inputs(x, w, b)\n@onnx_attr(size=k)\nop F(x; bias: bool) -> y {\n    param w: [2]\n    if bias {\n        param b: [2]\n    }\n    let k = 2\n}\n",
	);
	rejects("@onnx_attr(size=nope)\nop F(x) -> y\n", Code::UnknownName);
	accepts("@label(anything)\nop F(x) -> y\n");
}

#[test]
fn std_modules_have_no_diagnostics() {
	for module in StdModule::ALL {
		let text = format!("import {}\n", module.name());
		let (codes, rendered, semantics) = check_files(&text, &[]);
		assert!(codes.is_empty(), "{rendered}");
		assert!(semantics.signatures.len() > 50);
	}
}

/// Random edits of the std sources must never make the checker panic or loop.
#[test]
fn random_programs_do_not_panic() {
	let sources = [StdModule::Core.source(), StdModule::Nn.source()];
	let mut random = Lcg::new(6);
	// each iteration loads and checks the std modules, so a long run uses a twentieth of the count
	for _ in 0..random_iterations(4000) / 20 {
		let source = random.pick(&sources).copied().unwrap_or_default();
		let mut lines: Vec<&str> = source.lines().collect();
		for _ in 0..random.below(8) + 1 {
			let len = u64::try_from(lines.len()).unwrap_or(0);
			let a = usize::try_from(random.below(len)).unwrap_or(0);
			let b = usize::try_from(random.below(len)).unwrap_or(0);
			match random.below(3) {
				0 if a < lines.len() => {
					lines.remove(a);
				}
				1 if a < lines.len() && b < lines.len() => lines.swap(a, b),
				_ if a < lines.len() && b < lines.len() => {
					let line = lines[b];
					lines.insert(a, line);
				}
				_ => {}
			}
		}
		let text = lines.join("\n");
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let program = load_program(
			"r.sinnd",
			text.into_bytes(),
			&mut MemoryLoader::new(),
			&mut map,
			&mut diagnostics,
		);
		check_program(&program, &mut diagnostics);
	}
}

#[test]
fn rearrange_binds_the_new_names_of_its_from_pattern_7_5() {
	// `N` and `D` name the dims of the input; `h` and `e` become shape symbols
	accepts(&body(
		"let k = n\ny = Rearrange(x, [N, (k, e)], [k, N, e])\nlet total = k * e\ny = Linear(y; out=total)",
	));
	// a name of `to` must be one of `from`, so unbound names never reach `to`
	rejects(&body("y = Rearrange(x, [N, D], [N, D, q])"), Code::PatternAxesDiffer);
	// pattern names are static dims, not tensors or other static values
	rejects(&body("y = Rearrange(x, [z, D], [D, z])"), Code::ExpectedStatic);
	rejects(&body("y = Rearrange(x, [flag, D], [D, flag])"), Code::TypeMismatch);
	rejects(&body("let S = (1, 2)\ny = Rearrange(x, [S..., D], [D, S...])"), Code::TypeMismatch);
	// the call takes three positional arguments and a tensor
	rejects(&body("y = Rearrange(x, [N, D])"), Code::MissingArgument);
	rejects(&body("y = Rearrange(x, [N, D], [D, N], [N])"), Code::TooManyArguments);
	rejects(&body("y = Rearrange(x, [N, D]; to=[D, N])"), Code::UnknownArgument);
	rejects(&body("y = Rearrange(n, [N, D], [D, N])"), Code::ExpectedTensor);
	rejects(&body("y = Rearrange(x, [N, D + 1], [N, D])"), Code::InvalidPattern);
	rejects(&body("y = Rearrange(x, [N, N], [N])"), Code::RepeatedPatternName);
}

#[test]
fn rearrange_can_be_shadowed_7_5() {
	// spec §6.4: a definition shadows the builtin, with a warning
	let text = "op Rearrange(x) -> y\n\nlayer T(x) -> y {\n    y = Rearrange(x)\n}\n";
	assert_eq!(codes(text), [Code::ShadowedImport]);
}
