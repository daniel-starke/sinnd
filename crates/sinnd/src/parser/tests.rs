//! Tests of the parser: one or more per grammar production (spec App. A), error recovery,
//! diagnostics and random input.

use super::*;
use crate::ast::dump::{dump, dump_expr, dump_stmt};
use crate::diag::Severity;
use crate::source::SourceMap;
use crate::testing::{Lcg, random_iterations};

fn parse_text(text: &str) -> (Parsed, Vec<Code>) {
	let mut map = SourceMap::new();
	let id = map.add("t.sinnd", text);
	let mut diagnostics = Diagnostics::with_error_limit(10_000);
	let parsed = parse(id, map.text(id), &mut diagnostics);
	(parsed, diagnostics.items().iter().map(|d| d.code).collect())
}

/// Parses a file that must have no diagnostics and returns its dump.
fn file(text: &str) -> String {
	let (parsed, codes) = parse_text(text);
	assert!(codes.is_empty(), "unexpected {codes:?} for {text:?}");
	dump(&parsed.file)
}

fn codes(text: &str) -> Vec<Code> {
	parse_text(text).1
}

/// Parses statements inside a layer body; returns the dumps of the statements.
fn stmts(body: &str) -> Vec<String> {
	let text = format!("layer L(x) -> y {{\n{body}\n}}\n");
	let (parsed, codes) = parse_text(&text);
	assert!(codes.is_empty(), "unexpected {codes:?} for {body:?}");
	let definition = parsed.file.definitions.first().expect("a definition");
	definition.body.as_ref().expect("a body").stmts.iter().map(dump_stmt).collect()
}

fn stmt(body: &str) -> String {
	let all = stmts(body);
	assert_eq!(all.len(), 1, "{all:?}");
	all.into_iter().next().unwrap_or_default()
}

/// Parses `y = <text>` and returns the dump of the expression.
fn expr(text: &str) -> String {
	let source = format!("layer L(x) -> y {{\ny = {text}\n}}\n");
	let (parsed, codes) = parse_text(&source);
	assert!(codes.is_empty(), "unexpected {codes:?} for {text:?}");
	let body = parsed.file.definitions[0].body.as_ref().unwrap();
	match &body.stmts[0].kind {
		StmtKind::Assign { value: Value::Expr(expr), .. } => dump_expr(expr),
		other => panic!("{other:?}"),
	}
}

fn body_codes(body: &str) -> Vec<Code> {
	codes(&format!("layer L(x) -> y {{\n{body}\n}}\n"))
}

#[test]
fn imports_4() {
	assert_eq!(
		file(
			"import std.nn\nimport std.nn: Conv, BatchNorm\nimport std.nn as nn\nimport \"blocks.sinnd\"\nimport \"vision/vit.sinnd\": PatchEmbed\n"
		),
		"(file\n  (import std.nn)\n  (import std.nn (names Conv BatchNorm))\n  (import std.nn (as nn))\n  (import \"blocks.sinnd\")\n  (import \"vision/vit.sinnd\" (names PatchEmbed)))\n"
	);
	assert_eq!(codes("op A() -> y\nimport std.nn\n"), [Code::ImportAfterDefinition]);
	assert_eq!(codes("import\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("import std.nn x\n"), [Code::UnexpectedToken]);
}

#[test]
fn signatures_5_1() {
	assert_eq!(
		file(
			"layer Dense(x: [B..., I]; out: int, use_bias: bool = true, act: layer = Identity)\n    -> (y: [B..., out]) {\n}\n"
		),
		"(file\n  (layer Dense\n    (input x (shape B... I))\n    ;\n    (hparam out int)\n    (hparam use_bias bool (= true))\n    (hparam act layer (= Identity))\n    (outputs (y (shape B... out)))\n    (block)))\n"
	);
	assert_eq!(
		file("op Concat(xs...; axis: int) -> y\n"),
		"(file\n  (op Concat\n    (input xs...)\n    ;\n    (hparam axis int)\n    (output (y))))\n"
	);
	assert_eq!(
		file("op A(x, mask = nothing, xs...: [N, _]) -> (y: [N], z)\n"),
		"(file\n  (op A\n    (input x)\n    (input mask (= nothing))\n    (input xs... (shape N _))\n    (outputs (y (shape N)) (z))))\n"
	);
	assert_eq!(
		file("model M(; n = 3, h: int = 4D) -> y: [N, D] {}\n"),
		"(file\n  (model M\n    ;\n    (hparam n (= 3))\n    (hparam h int (= (juxt 4 D)))\n    (output (y (shape N D)))\n    (block)))\n"
	);
	assert_eq!(
		file("op Split(x; sizes: (int...)) -> (ys...) {\n    ys: shapes\n}\n"),
		"(file\n  (op Split\n    (input x)\n    ;\n    (hparam sizes (variadic int))\n    (outputs (ys...))\n    (block\n      (shapes ys shapes))))\n"
	);
	assert_eq!(
		file("op A(x;) -> y\n"),
		"(file\n  (op A\n    (input x)\n    ;\n    (output (y))))\n"
	);
}

#[test]
fn signature_errors_5_1() {
	assert_eq!(codes("op A(x) y\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("op A(x = 1) -> y\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("op A(; n) -> y\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("op A(x; n: int; m: int) -> y\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("layer A(x) -> y\n"), [Code::MissingBody]);
	assert_eq!(codes("model A(x) -> y\n{\n}\n"), [Code::UnexpectedToken]);
	assert_eq!(
		codes(
			"op A(x) -> y z
"
		),
		[Code::UnexpectedToken]
	);
	assert_eq!(codes("op end(x) -> y\n"), [Code::UnexpectedToken]);
	// spec §5.3: the op body declares the element shapes of a variadic output
	assert_eq!(codes("op A(x) -> (ys...: [N])\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("x = 1\n"), [Code::UnexpectedToken]);
}

#[test]
fn header_continues_with_arrow_line_3_2() {
	let text = "model Encoder(tokens: [N, T]; vocab: int = 32000,\n              dim: int = 512)\n    -> (h: [N, T, dim]) {\n    h = tokens\n}\n";
	assert!(file(text).contains("(hparam dim int (= 512))"));
}

#[test]
fn hyper_parameter_types_5_2() {
	let types = |ty: &str| {
		let dumped = file(&format!("op A(; p: {ty}) -> y\n"));
		let line = dumped.lines().find(|l| l.contains("(hparam p")).unwrap_or("").trim().to_owned();
		let ty = line.trim_start_matches("(hparam p ");
		ty.strip_suffix(')').unwrap_or(ty).to_owned()
	};
	assert_eq!(types("int"), "int");
	assert_eq!(types("float"), "float");
	assert_eq!(types("bool"), "bool");
	assert_eq!(types("string"), "string");
	assert_eq!(types("shape"), "shape");
	assert_eq!(types("layer"), "layer");
	assert_eq!(types("array"), "array");
	assert_eq!(types("enum(:same, :valid)"), "(enum :same :valid)");
	assert_eq!(types("(int, int)"), "(tuple int int)");
	assert_eq!(types("(int...)"), "(variadic int)");
	assert_eq!(types("(int, int) | enum(:same)"), "(union (tuple int int) (enum :same))");
	assert_eq!(types("int |\n float"), "(union int float)");
}

#[test]
fn one_tuple_type_needs_a_comma_5_2() {
	let dumped = file("op A(; p: (int,), q: (int | float), r: (int | float...)) -> y\n");
	assert!(dumped.contains("(hparam p (tuple int))"), "{dumped}");
	assert!(dumped.contains("(hparam q (paren (union int float)))"), "{dumped}");
	assert!(dumped.contains("(hparam r (variadic (union int float)))"), "{dumped}");
}

#[test]
fn type_errors_5_2() {
	assert_eq!(codes("op A(; p: integer) -> y\n"), [Code::UnknownType]);
	assert_eq!(codes("op A(; p: enum(a)) -> y\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("op A(; p: (int int)) -> y\n"), [Code::UnexpectedToken]);
	assert_eq!(codes("op A(; p: ()) -> y\n"), [Code::UnexpectedToken]);
}

#[test]
fn shapes_7_1() {
	assert_eq!(expr("[N, 3, 224, 224]"), "(shape N 3 224 224)");
	assert_eq!(expr("[N, 2C, H / 2, W / 2]"), "(shape N (juxt 2 C) (/ H 2) (/ W 2))");
	assert_eq!(expr("[N, _, D]"), "(shape N _ D)");
	assert_eq!(expr("[..., D]"), "(shape ... D)");
	assert_eq!(expr("[B..., D]"), "(shape B... D)");
	assert_eq!(expr("[]"), "(shape)");
	assert_eq!(expr("[_ + 1]"), "(shape (+ _ 1))");
	assert_eq!(expr("[_, len(S)]"), "(shape _ (call len S))");
}

#[test]
fn shape_errors_7_1() {
	assert_eq!(body_codes("y = [..., ..., D]"), [Code::MultipleVariadicDims]);
	assert_eq!(
		codes(
			"op A(x: [..., B..., D]) -> y
"
		),
		[Code::MultipleVariadicDims]
	);
	assert_eq!(
		codes(
			"op A(x: [S..., ...]) -> y
"
		),
		[Code::MultipleVariadicDims]
	);
	// spec §7.1: shapes that do not bind symbols may splat several bound shapes
	assert_eq!(expr("[A..., n, B...]"), "(shape A... n B...)");
	assert_eq!(
		codes(
			"op A(x: [S...]) -> y: [S..., S...]
"
		),
		[]
	);
	assert_eq!(body_codes("y = [f(S)..., D]"), [Code::MisplacedSplat]);
	assert_eq!(body_codes("y = [N, ]"), [Code::UnexpectedToken]);
}

#[test]
fn precedence_8_3() {
	assert_eq!(expr("-x^2"), "(- (^ x 2))");
	assert_eq!(expr("0:L-1"), "(range 0 (- L 1))");
	assert_eq!(expr("q * k' / √d"), "(/ (* q (' k)) (√ d))");
	assert_eq!(expr("a + b * c"), "(+ a (* b c))");
	assert_eq!(expr("a - b - c"), "(- (- a b) c)");
	assert_eq!(expr("a ^ b ^ c"), "(^ a (^ b c))");
	assert_eq!(expr("a .^ b"), "(.^ a b)");
	assert_eq!(expr("a || b && c"), "(|| a (&& b c))");
	assert_eq!(expr("a .| b .& c"), "(.| a (.& b c))");
	assert_eq!(expr("a < b && c >= d"), "(&& (< a b) (>= c d))");
	assert_eq!(expr("!a == b"), "(== (! a) b)");
	assert_eq!(expr("a + b == c * d"), "(== (+ a b) (* c d))");
	assert_eq!(expr("0:n == r"), "(== (range 0 n) r)");
	assert_eq!(expr("D % heads == 0"), "(== (% D heads) 0)");
	assert_eq!(expr("x ÷ 2 + 1"), "(+ (÷ x 2) 1)");
	assert_eq!(expr("a ⊙ b .* c"), "(.* (⊙ a b) c)");
	assert_eq!(expr("(1 - z) .* h + z .* h2"), "(+ (.* (paren (- 1 z)) h) (.* z h2))");
}

#[test]
fn prefix_operator_in_exponent_8_3() {
	assert_eq!(expr("2^-i"), "(^ 2 (- i))");
	assert_eq!(expr("a^-b^c"), "(^ a (- (^ b c)))");
	assert_eq!(expr("2 .^ -x"), "(.^ 2 (- x))");
}

#[test]
fn numeric_juxtaposition_3_5() {
	assert_eq!(expr("2C"), "(juxt 2 C)");
	assert_eq!(expr("4D * x"), "(* (juxt 4 D) x)");
	assert_eq!(expr("2C^2"), "(juxt 2 (^ C 2))");
	assert_eq!(expr("-2C"), "(- (juxt 2 C))");
	assert_eq!(expr("2(a + b)"), "(juxt 2 (paren (+ a b)))");
	assert_eq!(expr("0.5x'"), "(juxt 0.5 (' x))");
	assert_eq!(expr("2f(x)"), "(juxt 2 (call f x))");
	// spec §8.3: a juxtaposition in an exponent belongs to it, as in Julia
	assert_eq!(expr("2^3C"), "(^ 2 (juxt 3 C))");
	assert_eq!(expr("x^2C^2"), "(^ x (juxt 2 (^ C 2)))");
}

#[test]
fn comparisons_do_not_chain_8_2() {
	assert_eq!(body_codes("y = a < b < c"), [Code::ChainedComparison]);
	assert_eq!(body_codes("y = a == b != c"), [Code::ChainedComparison]);
	assert_eq!(expr("(a < b) < c"), "(< (paren (< a b)) c)");
}

#[test]
fn literals_3_5() {
	assert_eq!(expr("42"), "42");
	assert_eq!(expr("1e-5"), "1e-5");
	assert_eq!(expr("3.0"), "3.0");
	assert_eq!(expr("\"Stem\""), "\"Stem\"");
	assert_eq!(expr(":same"), ":same");
	assert_eq!(expr("true"), "true");
	assert_eq!(expr("nothing"), "nothing");
	assert_eq!(expr("(3, 3)"), "(tuple 3 3)");
	assert_eq!(expr("(1,)"), "(tuple 1)");
	assert_eq!(expr("()"), "(tuple)");
	assert_eq!(expr("(x)"), "(paren x)");
	assert_eq!(expr("((1, 0), (2, 0))"), "(tuple (tuple 1 0) (tuple 2 0))");
	assert_eq!(body_codes("y = (1, 2,)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = (1 2)"), [Code::UnexpectedToken]);
}

#[test]
fn calls_9_1() {
	assert_eq!(expr("Conv(x, out=64, kernel=3)"), "(call Conv x (= out 64) (= kernel 3))");
	assert_eq!(expr("Conv(x; out=64)"), "(call Conv x ; (= out 64))");
	assert_eq!(expr("Encoder(; dim=256)"), "(call Encoder ; (= dim 256))");
	assert_eq!(expr("f(x;)"), "(call f x ;)");
	assert_eq!(expr("f()"), "(call f)");
	assert_eq!(expr("Concat(feats..., axis=1)"), "(call Concat (... feats) (= axis 1))");
	assert_eq!(expr("LSTMCell(x, h, c).h"), "(. (call LSTMCell x h c) h)");
	assert_eq!(expr("nn.Conv2d(x)"), "(call (. nn Conv2d) x)");
	assert_eq!(expr("blocks[3].attn.weight"), "(. (. (index blocks 3) attn) weight)");
	assert_eq!(expr("blocks[i](x)"), "(call (index blocks i) x)");
	assert_eq!(expr("f(x)'"), "(' (call f x))");
	assert_eq!(expr("x''"), "(' (' x))");
	// a bare name after the `;` is short for `name=name`
	assert_eq!(expr("f(x; out, k=3, dim)"), "(call f x ; (= out out) (= k 3) (= dim dim))");
	assert_eq!(expr("Encoder(; dim)"), "(call Encoder ; (= dim dim))");
	assert_eq!(body_codes("y = f(; 1)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = f(; a.b)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = f(; x...)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = f(a; b=1; c=2)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = f(a,)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = x.0"), [Code::UnexpectedToken]);
}

#[test]
fn splat_only_in_arguments_and_shapes_9_1() {
	assert_eq!(body_codes("y = xs..."), [Code::MisplacedSplat]);
	assert_eq!(body_codes("y = (xs..., a)"), [Code::MisplacedSplat]);
	assert_eq!(expr("f(a + b...)"), "(call f (... (+ a b)))");
}

#[test]
fn indexing_11() {
	assert_eq!(expr("x[0]"), "(index x 0)");
	assert_eq!(expr("x[:, 0, :]"), "(index x : 0 :)");
	assert_eq!(expr("x[:, 1:end, :]"), "(index x : (range 1 end) :)");
	assert_eq!(expr("x[:, 0:T-1]"), "(index x : (range 0 (- T 1)))");
	assert_eq!(expr("x[..., -1]"), "(index x ... (- 1))");
	assert_eq!(expr("x[:, 0:2:end]"), "(index x : (range 0 2 end))");
	assert_eq!(expr("pos[0:T, :]"), "(index pos (range 0 T) :)");
	assert_eq!(body_codes("y = x[]"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = x[:end]"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("y = x[0:1:2:3]"), [Code::UnexpectedToken]);
}

#[test]
fn assignments_6_2_6_3() {
	assert_eq!(stmt("x = BatchNorm(x)"), "(assign x (call BatchNorm x))");
	assert_eq!(stmt("(h, c) = LSTMCell(x, h, c)"), "(assign (targets h c) (call LSTMCell x h c))");
	assert_eq!(stmt("(_, c) = f(x)"), "(assign (targets _ c) (call f x))");
	assert_eq!(stmt("_ = f(x)"), "(assign _ (call f x))");
	assert_eq!(
		stmt("h: [N, T, D] = Linear(x, out=D)"),
		"(assign h (shape N T D) (call Linear x (= out D)))"
	);
	assert_eq!(stmt("y: [N, out, Ho, Wo]"), "(decl y (shape N out Ho Wo))");
	assert_eq!(body_codes("(a, b): [N] = f(x)"), [Code::ShapeOnDestructuring]);
	assert_eq!(body_codes("f(x)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("x"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("x = 1 y = 2"), [Code::UnexpectedToken]);
	// spec §5.3: `ys: shapes` declares the element shapes of a variadic output
	assert_eq!(stmt("ys: shapes"), "(shapes ys shapes)");
	assert_eq!(stmt("ys: f(sizes)"), "(shapes ys (call f sizes))");
	assert_eq!(body_codes("ys: shapes = f(x)"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("x.y = 1"), [Code::UnexpectedToken]);
}

#[test]
fn let_param_state_6_1_10() {
	assert_eq!(stmt("let Dh = D / heads"), "(let Dh (/ D heads))");
	assert_eq!(stmt("let (a, (b, c)) = t"), "(let (tuple a (tuple b c)) t)");
	assert_eq!(stmt("let enc = Encoder(; dim=256)"), "(let enc (call Encoder ; (= dim 256)))");
	assert_eq!(stmt("param W: [I, out]"), "(param W (shape I out))");
	assert_eq!(stmt("param W"), "(param W)");
	assert_eq!(stmt("state running_mean: [C]"), "(state running_mean (shape C))");
	assert_eq!(
		stmt("let blocks = for i in 0:depth {\n    yield Block(; heads=heads)\n}"),
		"(let blocks (for i (range 0 depth) (block\n  (yield (call Block ; (= heads heads))))))"
	);
	assert_eq!(body_codes("let ys = scan x in xs {\n}"), [Code::LetLoop]);
	assert_eq!(body_codes("let t = while c {\n}"), [Code::LetLoop]);
	assert_eq!(body_codes("let = 1"), [Code::UnexpectedToken]);
}

#[test]
fn if_and_cond_12_2_12_3() {
	assert_eq!(
		stmt("if a {\n    y = 1\n} else if b {\n    y = 2\n} else {\n    y = 3\n}"),
		"(if a (block\n  (assign y 1)) (else-chain b (block\n  (assign y 2)) (else (block\n  (assign y 3)))))"
	);
	assert_eq!(
		stmt("cond Any(mask) { y = f(x) } else { y = x }"),
		"(cond (call Any mask) (block\n  (assign y (call f x))) (else (block\n  (assign y x))))"
	);
	assert_eq!(body_codes("if a {\n}\nelse {\n}"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("if a {\n} else cond b {\n}"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("if a\n{\n}"), [Code::UnexpectedToken]);
}

#[test]
fn loops_12_5_to_12_7() {
	assert_eq!(
		stmt("for (width, stride) in zip((64, 128), (1, 2)) { x = f(x) }"),
		"(loop (for (tuple width stride) (call zip (tuple 64 128) (tuple 1 2)) (block\n  (assign x (call f x)))))"
	);
	assert_eq!(
		stmt("ys = scan xt in x, axis=1 {\n    h = cell(xt, h)\n    yield h\n}"),
		"(assign ys (scan xt x (= axis 1) (block\n  (assign h (call cell xt h))\n  (yield h))))"
	);
	assert_eq!(
		stmt("scan (a, b) in (x, y), axis=1,\n    reverse=true {\n}"),
		"(loop (scan (tuple a b) (tuple x y) (= axis 1) (= reverse true) (block)))"
	);
	assert_eq!(
		stmt("tokens = while !All(done), max=max_len, axis=1 {\n    yield tok\n}"),
		"(assign tokens (while (! (call All done)) (= max max_len) (= axis 1) (block\n  (yield tok))))"
	);
	assert_eq!(stmt("yield (a, b)"), "(yield (tuple a b))");
	assert_eq!(body_codes("for i 0:3 {\n}"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("for i in xs, axis=1 {\n}"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("scan x in xs, 1 {\n}"), [Code::UnexpectedToken]);
}

#[test]
fn group_assert_docstrings_12_8_12_9_14() {
	assert_eq!(
		stmt("group \"Stem\" {\n    x = f(x)\n}"),
		"(group \"Stem\" (block\n  (assign x (call f x))))"
	);
	assert_eq!(
		stmt("assert D % heads == 0, \"heads must divide D\""),
		"(assert (== (% D heads) 0) \"heads must divide D\")"
	);
	assert_eq!(stmt("assert T <= context"), "(assert (<= T context))");
	assert_eq!(stmt("\"\"\"doc\"\"\""), "(doc \"doc\")");
	assert_eq!(body_codes("group Stem {\n}"), [Code::UnexpectedToken]);
	assert_eq!(body_codes("assert a, b"), [Code::UnexpectedToken]);
}

#[test]
fn annotations_13() {
	assert_eq!(
		stmt("@label(\"Query projection\") q = Linear(x, out=D)"),
		"(assign (@label \"Query projection\") q (call Linear x (= out D)))"
	);
	assert_eq!(
		stmt("@unroll\nfor i in 0:3 { x = Block(x) }").split('\n').next(),
		Some("(loop (@unroll) (for i (range 0 3) (block")
	);
	assert_eq!(
		stmt("@init(:kaiming_normal) param W: [I, out]"),
		"(param (@init :kaiming_normal) W (shape I out))"
	);
	assert_eq!(stmt("@a @b(1)\n@c x = 1"), "(assign (@a) (@b 1) (@c) x 1)");
	let dumped = file(
		"@collapsed\nlayer MLP(x; hidden: int) -> (y) {}\nmodel LM(@dtype(:int64) tokens: [N, T]) -> (logits) {}\n",
	);
	assert!(dumped.contains("(layer MLP (@collapsed)"), "{dumped}");
	assert!(dumped.contains("(input (@dtype :int64) tokens (shape N T))"), "{dumped}");
	let dumped = file("@onnx(\"DeformConv\", domain=\"com.example\", version=1)\nop A() -> y\n");
	assert!(dumped.contains("(@onnx \"DeformConv\" (= domain \"com.example\") (= version 1))"));
	// spec §9.1: a keyword before `=` names an argument (ONNX attribute `group`)
	assert_eq!(
		stmt("@onnx_attr(group=groups) x = f(in=1)"),
		"(assign (@onnx_attr (= group groups)) x (call f (= in 1)))"
	);
	assert_eq!(body_codes("x = f(group)"), [Code::UnexpectedToken]);
}

#[test]
fn annotation_arguments_touch_the_name_13() {
	assert_eq!(stmt("@hidden (a, b) = f(x)"), "(assign (@hidden) (targets a b) (call f x))");
}

#[test]
fn dangling_annotations_13() {
	assert_eq!(body_codes("x = 1\n@label(\"a\")"), [Code::DanglingAnnotation]);
	assert_eq!(codes("@a\nimport std.nn\n"), [Code::DanglingAnnotation]);
	assert_eq!(codes("@a\n"), [Code::DanglingAnnotation]);
}

#[test]
fn recovers_at_the_next_statement() {
	let (parsed, codes) = parse_text("layer A(x) -> y {\n    y = )\n    w = 2\n}\nop B(x) -> y\n");
	assert_eq!(codes, [Code::UnmatchedClosingBracket]);
	let body = parsed.file.definitions[0].body.as_ref().unwrap();
	assert_eq!(body.stmts.len(), 1);
	assert_eq!(parsed.file.definitions.len(), 2);
	let (parsed, codes) = parse_text(
		"layer A(x) -> y {\n    y = 1 2\n    if a {\n        b = !\n    }\n    w = 2\n}\n",
	);
	assert_eq!(codes, [Code::UnexpectedToken, Code::UnexpectedToken]);
	let body = parsed.file.definitions[0].body.as_ref().unwrap();
	assert_eq!(body.stmts.len(), 2);
}

#[test]
fn recovers_at_the_next_definition() {
	let (parsed, codes) = parse_text("layer A(x -> y {\n}\nop B(x) -> y\n");
	assert_eq!(codes, [Code::UnclosedBracket]);
	assert!(parsed.file.definitions.is_empty());
	let (parsed, codes) = parse_text("layer A(x) -> y z {\n    w = 1\n}\nop B(x) -> y\n");
	assert_eq!(codes, [Code::UnexpectedToken]);
	assert_eq!(parsed.file.definitions.len(), 1);
}

#[test]
fn bracket_errors_are_not_repeated() {
	assert_eq!(codes("layer A(x) -> y {\n    y = f(x\n}\n"), [Code::UnclosedBracket]);
	assert_eq!(codes("layer A(x) -> y {\n    y = f(x]\n}\n"), [Code::MismatchedClosingBracket]);
	assert_eq!(codes("layer A(x) -> y {\n    y = x)\n}\n"), [Code::UnmatchedClosingBracket]);
	assert_eq!(codes("layer A(x) -> y {\n    y = x\n"), [Code::UnclosedBracket]);
	assert_eq!(codes("}\nop A() -> y\n"), [Code::UnmatchedClosingBracket]);
	// an independent error in a later statement is still reported
	assert_eq!(
		codes("layer A(x) -> y {\n    y = x)\n    z = = 1\n}\n"),
		[Code::UnmatchedClosingBracket, Code::UnexpectedToken]
	);
}

#[test]
fn nesting_depth_is_limited() {
	let deep = |depth: usize, open: &str, close: &str| {
		format!("layer A(x) -> y {{\n    y = {}x{}\n}}\n", open.repeat(depth), close.repeat(depth))
	};
	assert!(codes(&deep(MAX_NESTING_DEPTH - 8, "(", ")")).is_empty());
	assert_eq!(codes(&deep(MAX_NESTING_DEPTH + 1, "(", ")")), [Code::NestingTooDeep]);
	assert_eq!(codes(&deep(100_000, "(", ")")), [Code::NestingTooDeep]);
	assert_eq!(codes(&deep(100_000, "-", "")), [Code::NestingTooDeep]);
	assert_eq!(codes(&deep(100_000, "[", "]")), [Code::NestingTooDeep]);
	// long operator and postfix chains build deep trees, too
	let chain = format!("layer A(x) -> y {{\n    y = x{}\n}}\n", " + x".repeat(100_000));
	assert_eq!(codes(&chain), [Code::NestingTooDeep]);
	let chain = format!("layer A(x) -> y {{\n    y = x{}\n}}\n", "'".repeat(100_000));
	assert_eq!(codes(&chain), [Code::NestingTooDeep]);
	let blocks =
		format!("layer A(x) -> y {{\n{}{}}}\n", "if a {\n".repeat(1000), "}\n".repeat(1000));
	assert_eq!(codes(&blocks), [Code::NestingTooDeep]);
}

#[test]
fn deep_nesting_fits_a_small_stack() {
	// the apps run the parser on the main thread, which has 1 MiB of stack on some platforms
	let handle = std::thread::Builder::new()
		.stack_size(1 << 20)
		.spawn(|| {
			let text = format!(
				"layer A(x) -> y {{\n    y = {}x{}\n}}\n",
				"f(-[2^(".repeat(MAX_NESTING_DEPTH / 3),
				")]))".repeat(MAX_NESTING_DEPTH / 3)
			);
			let (parsed, _) = parse_text(&text);
			let _ = dump(&parsed.file);
		})
		.unwrap();
	assert!(handle.join().is_ok());
}

#[test]
fn spans_cover_nodes() {
	let text = "layer A(x) -> y {\n    y = f(a, b=2C)' .+ x[0:3]\n}\n";
	let (parsed, codes) = parse_text(text);
	assert!(codes.is_empty());
	let body = parsed.file.definitions[0].body.as_ref().unwrap();
	let StmtKind::Assign { value: Value::Expr(value), .. } = &body.stmts[0].kind else { panic!() };
	assert_eq!(&text[value.span.start..value.span.end], "f(a, b=2C)' .+ x[0:3]");
	let ExprKind::Binary { lhs, rhs, .. } = &value.kind else { panic!() };
	assert_eq!(&text[lhs.span.start..lhs.span.end], "f(a, b=2C)'");
	assert_eq!(&text[rhs.span.start..rhs.span.end], "x[0:3]");
	assert_eq!(
		&text[body.stmts[0].span.start..body.stmts[0].span.end],
		"y = f(a, b=2C)' .+ x[0:3]"
	);
	let definition = &parsed.file.definitions[0];
	assert_eq!(&text[definition.span.start..definition.span.end], text.trim_end());
}

fn check_invariants(text: &str) {
	let mut map = SourceMap::new();
	let id = map.add("r", text);
	let text = map.text(id);
	let mut diagnostics = Diagnostics::with_error_limit(10_000);
	let parsed = parse(id, text, &mut diagnostics);
	for diagnostic in diagnostics.items() {
		assert_eq!(diagnostic.severity, Severity::Error);
		assert!(diagnostic.span.end <= text.len(), "{diagnostic:?} in {text:?}");
		let _ = crate::diag::render(&map, diagnostic);
	}
	let _ = dump(&parsed.file);
	let source = crate::format::FormatSource { text, comments: &parsed.comments };
	let _ = crate::format::format(&parsed.file, Some(source));
	let _ = crate::format::format(&parsed.file, None);
}

#[test]
fn random_bytes_do_not_panic() {
	let mut rng = Lcg::new(0xba5e_f00d);
	for _ in 0..random_iterations(1_000) {
		let length = rng.below(96);
		let bytes: Vec<u8> = (0..length).map(|_| rng.byte()).collect();
		check_invariants(&String::from_utf8_lossy(&bytes));
	}
}

#[test]
fn random_token_soup_does_not_panic() {
	const PIECES: &[&str] = &[
		"layer ",
		"model ",
		"op ",
		"A",
		"x",
		"_",
		"2",
		"2C",
		"1.5",
		"\"s\"",
		"\"\"\"d\"\"\"",
		":a",
		"'",
		"(",
		")",
		"[",
		"]",
		"{",
		"}",
		",",
		";",
		".",
		"...",
		"->",
		"-",
		"+",
		"*",
		"^",
		"=",
		"==",
		"<",
		"!",
		".*",
		"√",
		"&&",
		"|",
		":",
		"@",
		"@a",
		"@b(",
		"let ",
		"param ",
		"if ",
		"else ",
		"cond ",
		"for ",
		" in ",
		"scan ",
		"while ",
		"yield ",
		"group ",
		"assert ",
		"import ",
		"end",
		"nothing",
		"int",
		"enum",
		"#c",
		"\n",
		" ",
		"x = ",
		"y: [N]",
		"f(x)",
		"x[0:3]",
	];
	let mut rng = Lcg::new(0x50_0b);
	for _ in 0..random_iterations(2_000) {
		let count = rng.below(40);
		let text: String = (0..count).filter_map(|_| rng.pick(PIECES).copied()).collect();
		check_invariants(&text);
	}
}
