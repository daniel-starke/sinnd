//! Tests of the formatter: canonical spacing, kept comments and line breaks, parentheses for
//! generated ASTs, and a random round trip from generated ASTs through text back to ASTs.

use super::*;
use crate::ast::dump::{dump, dump_without_parens};
use crate::diag::Diagnostics;
use crate::parser::parse;
use crate::source::{SourceId, SourceMap};
use crate::testing::{Lcg, random_iterations};
use crate::token::Spelling;

fn parse_ok(text: &str) -> (File, Vec<Span>) {
	let mut map = SourceMap::new();
	let id = map.add("t.sinnd", text);
	let mut diagnostics = Diagnostics::new();
	let parsed = parse(id, map.text(id), &mut diagnostics);
	assert!(!diagnostics.has_errors(), "{}\n{text}", crate::diag::render_all(&map, &diagnostics));
	(parsed.file, parsed.comments)
}

/// Formats `text` with its source and checks that the result is stable and keeps the AST.
fn formatted(text: &str) -> String {
	let (file, comments) = parse_ok(text);
	let out = format(&file, Some(FormatSource { text, comments: &comments }));
	let (again, again_comments) = parse_ok(&out);
	assert_eq!(dump(&again), dump(&file), "AST changed:\n{out}");
	let twice = format(&again, Some(FormatSource { text: &out, comments: &again_comments }));
	assert_eq!(twice, out, "not idempotent");
	out
}

fn assert_canonical(text: &str) {
	assert_eq!(formatted(text), text);
}

#[test]
fn normalizes_spacing() {
	assert_eq!(
		formatted("layer A( x:[N,D] ;out:int=3 )->y{\ny=f( x ,out=out )+1\n}\n"),
		"layer A(x: [N, D]; out: int = 3) -> y {\n    y = f(x, out=out) + 1\n}\n"
	);
	assert_eq!(
		formatted("op A(xs ... :[_ , ...] , m=nothing;k:(int,),e:enum( :a,:b )|int)->( y ,z )\n"),
		"op A(xs...: [_, ...], m = nothing; k: (int,), e: enum(:a, :b) | int) -> (y, z)\n"
	);
	assert_eq!(
		formatted("import std . nn as nn\nimport std.nn :A,B\nimport \"x.sinnd\"\n"),
		"import std.nn as nn\nimport std.nn: A, B\nimport \"x.sinnd\"\n"
	);
}

#[test]
fn indents_blocks_with_four_spaces() {
	assert_eq!(
		formatted("layer A(x) -> y {\n\tif a {\n\t\ty = x\n\t} else {\n  y = -x\n}\n}\n"),
		"layer A(x) -> y {\n    if a {\n        y = x\n    } else {\n        y = -x\n    }\n}\n"
	);
}

#[test]
fn keeps_spellings_and_literals_8_4() {
	assert_canonical(
		"layer A(x) -> y {\n    assert a ≤ b && c ≠ d, \"m\\tn\"\n    y = √x ⊙ x .≥ 1_000 ÷ 2 .* 1e-5\n    z = sqrt(x) .* 0x\n}\n",
	);
	assert_canonical(
		"layer A(x) -> y {\n    y = (x + 1) * ((2))\n    z = 2C^2 + 2^-i + x'' + x[:, 1:end, ...]\n}\n",
	);
	assert_canonical(
		"layer A(x) -> y {\n    \"\"\"\n    Doc\\x41.\n\n        Indented.\n    \"\"\"\n    y = x\n}\n",
	);
}

#[test]
fn keeps_line_breaks_in_signatures() {
	assert_canonical(
		"op Conv2d(x: [N, C, H, W];\n          out: int, kernel: (int, int),\n          groups: int = 1)\n    -> (y: [N, out, Ho, Wo]) {\n}\n",
	);
	// continuation lines align after the open bracket
	assert_eq!(
		formatted("op Conv(x;\n  out: int,\n            k: int) -> y\n"),
		"op Conv(x;\n        out: int,\n        k: int) -> y\n"
	);
	// a line break directly after the bracket indents one level
	assert_eq!(
		formatted("layer A(x) -> y {\n    y = f(\n  a,\n            b\n    )\n}\n"),
		"layer A(x) -> y {\n    y = f(\n        a,\n        b\n    )\n}\n"
	);
	assert_eq!(
		formatted("layer A(x) -> y {\n    y = a +\n  b +\n                c\n}\n"),
		"layer A(x) -> y {\n    y = a +\n        b +\n        c\n}\n"
	);
	assert_eq!(formatted("layer F(x)\n-> y {\n}\n"), "layer F(x)\n    -> y {\n}\n");
}

#[test]
fn keeps_comments_3_1() {
	assert_canonical(
		"# file comment\n\nimport std.nn  # trailing\n\n# before the layer\nlayer A(x) -> y {  # after the brace\n    # own line\n    y = x  # aligned\n    z = f(a,  # in a call\n          # own line in a call\n          b)\n    # at the end\n}\n# at the end of the file\n",
	);
	assert_eq!(
		formatted("layer A(x) -> y {\n y = x # one space\n     # misplaced\n}"),
		"layer A(x) -> y {\n    y = x # one space\n    # misplaced\n}\n"
	);
	assert_eq!(formatted("# only a comment"), "# only a comment\n");
	assert_eq!(formatted("op A() -> y # c\r\n"), "op A() -> y # c\n");
}

#[test]
fn writes_lf_for_crlf_sources() {
	assert_eq!(
		formatted(
			"layer A(x) -> y {
    \"\"\"Doc
    more.\"\"\"
    y = f(a,  # c
          b)
}
"
		),
		"layer A(x) -> y {
    \"\"\"Doc
    more.\"\"\"
    y = f(a,  # c
          b)
}
"
	);
}

#[test]
fn keeps_at_most_one_blank_line() {
	assert_eq!(
		formatted(
			"\n\nimport a\n\n\n\nimport b\nop A() -> y\nop B() -> y\n\n\n\nlayer C(x) -> y {\n\n\n    y = x\n\n\n\n    z = y\n\n}\n\n\n"
		),
		"import a\n\nimport b\n\nop A() -> y\n\nop B() -> y\n\nlayer C(x) -> y {\n    y = x\n\n    z = y\n}\n"
	);
}

#[test]
fn keeps_single_line_blocks() {
	assert_canonical("layer A(x) -> y {}\n\nlayer B(x) -> y {\n}\n");
	assert_eq!(formatted("op A() -> y\nop B() -> y\n"), "op A() -> y\n\nop B() -> y\n");
	assert_canonical(
		"layer A(x) -> y {\n    @unroll\n    for i in 0:3 { x = Block(x) }\n    if a { y = x } else { y = -x }\n}\n",
	);
	assert_eq!(
		formatted("layer A(x) -> y {\n    for i in 0:3 {  x = f(x)  }\n}\n"),
		"layer A(x) -> y {\n    for i in 0:3 { x = f(x) }\n}\n"
	);
}

#[test]
fn keeps_annotation_placement_13() {
	assert_canonical(
		"@collapsed\n@onnx(\"Conv\", domain=\"x\")\nop A(@dtype(:int64) t: [N]) -> y\n\n@a op B() -> y\n\nlayer C(x) -> y {\n    @label(\"q\") q = x\n    @hidden\n    (a, b) = f(x)\n    @hidden (c, d) = f(x)\n}\n",
	);
}

#[test]
fn formats_statements_12() {
	assert_canonical(
		"layer A(x: [N, T, I]; hidden: int) -> (ys: [N, T, hidden], h) {\n    \"\"\"Doc.\"\"\"\n    let cell = LSTMCell(; hidden=hidden)\n    param W: [I, hidden]\n    \"Weight.\"\n    state s\n    h: [N, hidden] = zeros([N, hidden])\n    c: [N, hidden]\n    (h, _) = cell(x, h, c)\n    ys = scan (xt, m) in (x, mask), axis=1, reverse=true {\n        h = cell(xt, h)\n        yield (h, m)\n    }\n    tokens = while !All(done), max=8 {\n        yield tok\n    }\n    let blocks = for (i, w) in enumerate(widths) {\n        yield Block(; heads=i)\n    }\n    cond Any(m) {\n        y = x\n    } else cond All(m) {\n        y = -x\n    }\n    group \"Stem\" {\n        assert T <= 3, \"short\"\n    }\n}\n",
	);
}

// --- generated ASTs (no source) ---

struct Builder {
	source: SourceId,
}

impl Builder {
	fn new() -> Self {
		let mut map = SourceMap::new();
		Builder { source: map.add("generated", "") }
	}

	fn span(&self) -> Span {
		Span::at(self.source, 0)
	}

	fn ident(&self, name: &str) -> Ident {
		Ident { name: name.to_owned(), span: self.span() }
	}

	fn expr(&self, kind: ExprKind) -> Expr {
		Expr { kind, span: self.span() }
	}

	fn name(&self, name: &str) -> Expr {
		self.expr(ExprKind::Name(name.to_owned()))
	}

	fn binary(&self, op: BinaryOp, lhs: Expr, rhs: Expr) -> Expr {
		self.expr(ExprKind::Binary { op, lhs: Box::new(lhs), rhs: Box::new(rhs) })
	}

	/// A file `layer L(x) -> y { y = <expr> }`.
	fn file_with(&self, value: Expr) -> File {
		let stmt = Stmt {
			annotations: Vec::new(),
			kind: StmtKind::Assign {
				targets: Targets { names: vec![self.ident("y")], parenthesized: false },
				shape: None,
				value: Value::Expr(value),
			},
			span: self.span(),
		};
		self.file_with_stmts(vec![stmt])
	}

	fn file_with_stmts(&self, stmts: Vec<Stmt>) -> File {
		let signature = Signature {
			inputs: vec![Input {
				annotations: Vec::new(),
				name: self.ident("x"),
				variadic: false,
				shape: None,
				optional: false,
				span: self.span(),
			}],
			semicolon: false,
			hparams: Vec::new(),
			outputs: vec![Output {
				name: self.ident("y"),
				variadic: false,
				shape: None,
				span: self.span(),
			}],
			outputs_parenthesized: false,
		};
		File {
			imports: Vec::new(),
			definitions: vec![Definition {
				annotations: Vec::new(),
				kind: DefinitionKind::Layer,
				name: self.ident("L"),
				signature,
				body: Some(Block { stmts, span: self.span() }),
				span: self.span(),
			}],
		}
	}
}

/// Formats a generated file without source; returns the body line of `y = ...`.
fn generated_value(file: &File) -> String {
	let text = format(file, None);
	let (reparsed, _) = parse_ok(&text);
	assert_eq!(dump_without_parens(&reparsed), dump_without_parens(file), "{text}");
	text.lines().nth(1).unwrap_or("").trim().trim_start_matches("y = ").to_owned()
}

#[test]
fn adds_parentheses_that_precedence_needs_8_3() {
	let b = Builder::new();
	let sum = b.binary(BinaryOp::Add, b.name("a"), b.name("b"));
	assert_eq!(
		generated_value(&b.file_with(b.binary(BinaryOp::Mul, sum.clone(), b.name("c")))),
		"(a + b) * c"
	);
	assert_eq!(
		generated_value(&b.file_with(b.binary(BinaryOp::Sub, b.name("c"), sum.clone()))),
		"c - (a + b)"
	);
	let negated = b.expr(ExprKind::Unary { op: UnaryOp::Neg, operand: Box::new(b.name("x")) });
	assert_eq!(
		generated_value(&b.file_with(b.binary(
			BinaryOp::Pow,
			negated.clone(),
			b.expr(ExprKind::Int(2))
		))),
		"(-x)^2"
	);
	assert_eq!(
		generated_value(&b.file_with(b.binary(BinaryOp::Pow, b.name("x"), negated))),
		"x^-x"
	);
	let power = b.binary(BinaryOp::Pow, b.name("a"), b.name("b"));
	assert_eq!(
		generated_value(&b.file_with(b.binary(BinaryOp::Pow, power, b.name("c")))),
		"(a^b)^c"
	);
	let less = b.binary(BinaryOp::Less, b.name("a"), b.name("b"));
	assert_eq!(
		generated_value(&b.file_with(b.binary(BinaryOp::Less, less, b.name("c")))),
		"(a < b) < c"
	);
	let range = b.expr(ExprKind::Range {
		start: Box::new(b.expr(ExprKind::Int(0))),
		step: None,
		stop: Box::new(sum.clone()),
	});
	assert_eq!(generated_value(&b.file_with(range.clone())), "0:a + b");
	let nested =
		b.expr(ExprKind::Range { start: Box::new(range), step: None, stop: Box::new(b.name("n")) });
	assert_eq!(generated_value(&b.file_with(nested)), "(0:a + b):n");
	let member = b.expr(ExprKind::Member { base: Box::new(sum), name: b.ident("w") });
	assert_eq!(generated_value(&b.file_with(member)), "(a + b).w");
}

#[test]
fn keeps_juxtaposition_lexable_3_5() {
	let b = Builder::new();
	let juxtapose = |operand: Expr| {
		b.file_with(b.expr(ExprKind::Juxtapose {
			coefficient: Box::new(b.expr(ExprKind::Int(2))),
			operand: Box::new(operand),
		}))
	};
	assert_eq!(generated_value(&juxtapose(b.name("C"))), "2C");
	assert_eq!(generated_value(&juxtapose(b.name("e"))), "2e");
	// `2e1` would be a float and `2_a` a digit separator
	assert_eq!(generated_value(&juxtapose(b.name("e1"))), "2(e1)");
	assert_eq!(generated_value(&juxtapose(b.name("_a"))), "2(_a)");
	assert_eq!(generated_value(&juxtapose(b.expr(ExprKind::Bool(true)))), "2(true)");
	let sum = b.binary(BinaryOp::Add, b.name("a"), b.name("b"));
	assert_eq!(generated_value(&juxtapose(sum)), "2(a + b)");
	let call = b.expr(ExprKind::Call {
		callee: Box::new(b.expr(ExprKind::Int(2))),
		args: Args { items: vec![Arg::Positional(b.name("x"))], semicolon: None, span: b.span() },
	});
	assert_eq!(generated_value(&b.file_with(call)), "(2)(x)");
}

#[test]
fn escapes_generated_strings_and_floats() {
	let b = Builder::new();
	let text = |value: &str, triple: bool| {
		b.expr(ExprKind::Str(StrLit { value: value.to_owned(), triple, span: b.span() }))
	};
	assert_eq!(
		generated_value(&b.file_with(text("a\"b\\c\n\t\u{1}", false))),
		"\"a\\\"b\\\\c\\n\\t\\u{1}\""
	);
	assert_eq!(format_float(1e-5), "1e-5");
	assert_eq!(format_float(3.0), "3.0");
	assert_eq!(format_float(1e20), "1e20");
	assert_eq!(generated_value(&b.file_with(b.expr(ExprKind::Float(0.1)))), "0.1");
	let negative = b.binary(BinaryOp::Pow, b.expr(ExprKind::Int(-2)), b.name("x"));
	assert_eq!(generated_value_unchecked(&b.file_with(negative)), "(-2)^x");
}

fn generated_value_unchecked(file: &File) -> String {
	let text = format(file, None);
	text.lines().nth(1).unwrap_or("").trim().trim_start_matches("y = ").to_owned()
}

// --- random round trip ---

const NAMES: &[&str] = &["x", "y", "C", "e", "E", "e1", "E2", "_a", "α", "Wₒ", "e_1", "int"];
const FLOATS: &[f64] = &[0.5, 1e-5, 3.0, 1e20, 2.5e-300, 0.1];
const STRINGS: &[&str] = &["", "a", "a\"b", "\\", "line\nbreak", "tab\t", "\u{7}", "\"\"\""];
const BINARY_OPS: &[BinaryOp] = &[
	BinaryOp::Add,
	BinaryOp::Sub,
	BinaryOp::Mul,
	BinaryOp::Div,
	BinaryOp::FloorDiv,
	BinaryOp::Rem,
	BinaryOp::Pow,
	BinaryOp::DotAdd,
	BinaryOp::DotSub,
	BinaryOp::DotMul(Spelling::Ascii),
	BinaryOp::DotMul(Spelling::Unicode),
	BinaryOp::DotDiv,
	BinaryOp::DotPow,
	BinaryOp::Eq,
	BinaryOp::NotEq(Spelling::Ascii),
	BinaryOp::NotEq(Spelling::Unicode),
	BinaryOp::Less,
	BinaryOp::LessEq(Spelling::Unicode),
	BinaryOp::Greater,
	BinaryOp::GreaterEq(Spelling::Ascii),
	BinaryOp::DotEq,
	BinaryOp::DotNotEq(Spelling::Unicode),
	BinaryOp::DotLess,
	BinaryOp::DotLessEq(Spelling::Ascii),
	BinaryOp::DotGreater,
	BinaryOp::DotGreaterEq(Spelling::Unicode),
	BinaryOp::And,
	BinaryOp::Or,
	BinaryOp::DotAnd,
	BinaryOp::DotOr,
];
const UNARY_OPS: &[UnaryOp] = &[UnaryOp::Neg, UnaryOp::Plus, UnaryOp::Not, UnaryOp::Sqrt];

struct Generator {
	rng: Lcg,
	builder: Builder,
}

impl Generator {
	fn chance(&mut self, percent: u64) -> bool {
		self.rng.below(100) < percent
	}

	fn pick<T: Copy>(&mut self, items: &[T]) -> T {
		*self.rng.pick(items).expect("non-empty")
	}

	fn ident(&mut self) -> Ident {
		let name = self.pick(NAMES);
		self.builder.ident(name)
	}

	fn number(&mut self) -> Expr {
		if self.chance(50) {
			self.builder.expr(ExprKind::Int(i64::try_from(self.rng.below(1000)).unwrap_or(0)))
		} else {
			let value = self.pick(FLOATS);
			self.builder.expr(ExprKind::Float(value))
		}
	}

	fn str_lit(&mut self) -> StrLit {
		let value = self.pick(STRINGS).to_owned();
		StrLit { value, triple: self.chance(30), span: self.builder.span() }
	}

	fn leaf(&mut self) -> Expr {
		let kind = match self.rng.below(9) {
			0 | 1 => return self.number(),
			2 => ExprKind::Str(self.str_lit()),
			3 => ExprKind::Symbol(self.pick(NAMES).to_owned()),
			4 => ExprKind::Bool(self.chance(50)),
			5 => ExprKind::Nothing,
			6 => ExprKind::End,
			_ => ExprKind::Name(self.pick(NAMES).to_owned()),
		};
		self.builder.expr(kind)
	}

	fn boxed(&mut self, depth: u32) -> Box<Expr> {
		Box::new(self.expr(depth))
	}

	fn expr(&mut self, depth: u32) -> Expr {
		if depth == 0 || self.chance(25) {
			return self.leaf();
		}
		let depth = depth - 1;
		let kind = match self.rng.below(12) {
			0 => ExprKind::Tuple((0..self.rng.below(4)).map(|_| self.expr(depth)).collect()),
			1 => ExprKind::Shape(self.shape(depth)),
			2 => ExprKind::Unary { op: self.pick(UNARY_OPS), operand: self.boxed(depth) },
			3 | 4 => {
				let op = self.pick(BINARY_OPS);
				ExprKind::Binary { op, lhs: self.boxed(depth), rhs: self.boxed(depth) }
			}
			5 => ExprKind::Juxtapose {
				coefficient: Box::new(self.number()),
				operand: self.boxed(depth),
			},
			6 => ExprKind::Range {
				start: self.boxed(depth),
				step: if self.chance(30) { Some(self.boxed(depth)) } else { None },
				stop: self.boxed(depth),
			},
			7 => ExprKind::Call { callee: self.boxed(depth), args: self.args(depth) },
			8 => {
				let count = 1 + self.rng.below(3);
				let indices = (0..count)
					.map(|_| match self.rng.below(4) {
						0 => Index::Full(self.builder.span()),
						1 => Index::Rest(self.builder.span()),
						_ => Index::Expr(self.expr(depth)),
					})
					.collect();
				ExprKind::Index { base: self.boxed(depth), indices }
			}
			9 => ExprKind::Member { base: self.boxed(depth), name: self.ident() },
			10 => ExprKind::Transpose(self.boxed(depth)),
			_ => return self.leaf(),
		};
		self.builder.expr(kind)
	}

	fn args(&mut self, depth: u32) -> Args {
		let mut items = Vec::new();
		for _ in 0..self.rng.below(3) {
			items.push(match self.rng.below(3) {
				0 => Arg::Named { name: self.ident(), value: self.expr(depth), punned: false },
				1 => {
					let inner = self.boxed(depth);
					Arg::Positional(self.builder.expr(ExprKind::Splat(inner)))
				}
				_ => Arg::Positional(self.expr(depth)),
			});
		}
		let semicolon = if self.chance(30) { Some(items.len()) } else { None };
		if semicolon.is_some() {
			for _ in 0..self.rng.below(3) {
				if self.chance(30) {
					// spec §9.1: `name` after the `;` is short for `name=name`
					let name = self.ident();
					let value = self.builder.expr(ExprKind::Name(name.name.clone()));
					items.push(Arg::Named { name, value, punned: true });
				} else {
					let value = self.expr(depth);
					items.push(Arg::Named { name: self.ident(), value, punned: false });
				}
			}
		}
		Args { items, semicolon, span: self.builder.span() }
	}

	fn shape(&mut self, depth: u32) -> Shape {
		let mut dims = Vec::new();
		let mut variadic = false;
		for _ in 0..self.rng.below(4) {
			dims.push(match self.rng.below(5) {
				0 => Dim::Unknown(self.builder.span()),
				1 if !variadic => {
					variadic = true;
					Dim::Any(self.builder.span())
				}
				2 if !variadic => {
					variadic = true;
					Dim::Variadic(self.ident())
				}
				_ => Dim::Expr(self.expr(depth)),
			});
		}
		Shape { dims, span: self.builder.span() }
	}

	fn ty(&mut self, depth: u32) -> Type {
		let kind = match self.rng.below(if depth == 0 { 7 } else { 11 }) {
			0 => TypeKind::Int,
			1 => TypeKind::Float,
			2 => TypeKind::Bool,
			3 => TypeKind::String,
			4 => TypeKind::Shape,
			5 => TypeKind::Layer,
			6 => TypeKind::Array,
			7 => TypeKind::Enum((0..1 + self.rng.below(3)).map(|_| self.ident()).collect()),
			8 => TypeKind::Tuple((0..1 + self.rng.below(3)).map(|_| self.ty(depth - 1)).collect()),
			9 => TypeKind::Variadic(Box::new(self.ty(depth - 1))),
			_ => TypeKind::Union((0..2 + self.rng.below(2)).map(|_| self.ty(depth - 1)).collect()),
		};
		Type { kind, span: self.builder.span() }
	}

	fn annotations(&mut self) -> Vec<Annotation> {
		(0..self.rng.below(3))
			.map(|_| Annotation {
				name: self.ident(),
				args: if self.chance(50) { Some(self.args(1)) } else { None },
				span: self.builder.span(),
			})
			.collect()
	}

	fn block(&mut self, depth: u32) -> Block {
		let stmts = (0..self.rng.below(4)).map(|_| self.stmt(depth)).collect();
		Block { stmts, span: self.builder.span() }
	}

	fn pattern(&mut self, depth: u32) -> Pattern {
		if depth == 0 || self.chance(60) {
			Pattern::Name(self.ident())
		} else {
			let items = (0..1 + self.rng.below(3)).map(|_| self.pattern(depth - 1)).collect();
			Pattern::Tuple(items, self.builder.span())
		}
	}

	fn options(&mut self) -> Vec<LoopOption> {
		(0..self.rng.below(3))
			.map(|_| LoopOption { name: self.ident(), value: self.expr(2) })
			.collect()
	}

	fn looping(&mut self, depth: u32, for_only: bool) -> Loop {
		let kind = match if for_only { 0 } else { self.rng.below(3) } {
			0 => LoopKind::For { pattern: self.pattern(2), iterable: self.expr(3) },
			1 => LoopKind::Scan {
				pattern: self.pattern(2),
				sequence: self.expr(3),
				options: self.options(),
			},
			_ => LoopKind::While { condition: self.expr(3), options: self.options() },
		};
		Loop { kind, body: self.block(depth.saturating_sub(1)), span: self.builder.span() }
	}

	fn conditional(&mut self, depth: u32) -> Conditional {
		let else_branch = match self.rng.below(3) {
			0 => None,
			1 => Some(Else::Block(self.block(depth.saturating_sub(1)))),
			_ => Some(Else::Chain(Box::new(self.conditional(depth.saturating_sub(1))))),
		};
		Conditional {
			condition: self.expr(3),
			then_body: self.block(depth.saturating_sub(1)),
			else_branch,
		}
	}

	fn stmt(&mut self, depth: u32) -> Stmt {
		let nested = depth > 0;
		let kind = match self.rng.below(if nested { 14 } else { 8 }) {
			0 => StmtKind::Doc(self.str_lit()),
			1 => StmtKind::Param {
				kind: if self.chance(50) { ParamKind::Param } else { ParamKind::State },
				name: self.ident(),
				shape: if self.chance(50) { Some(self.shape(2)) } else { None },
			},
			2 if self.chance(50) => {
				StmtKind::ShapeDecl { name: self.ident(), shape: self.shape(2) }
			}
			2 => {
				// a name or a call; an expression starting with `[` would parse as a shape
				let name = ExprKind::Name(self.pick(NAMES).to_owned());
				let shapes = if self.chance(50) {
					self.builder.expr(name)
				} else {
					let callee = self.builder.expr(name);
					let args = self.args(2);
					self.builder.expr(ExprKind::Call { callee: Box::new(callee), args })
				};
				StmtKind::OutputShapes { name: self.ident(), shapes }
			}
			3 => StmtKind::Yield(self.expr(3)),
			4 => StmtKind::Assert {
				condition: self.expr(3),
				message: if self.chance(50) { Some(self.str_lit()) } else { None },
			},
			5 => StmtKind::Let { pattern: self.pattern(2), value: Value::Expr(self.expr(4)) },
			6 => {
				let parenthesized = self.chance(30);
				let count = if parenthesized { 1 + self.rng.below(3) } else { 1 };
				let names = (0..count).map(|_| self.ident()).collect();
				StmtKind::Assign {
					targets: Targets { names, parenthesized },
					shape: if !parenthesized && self.chance(30) {
						Some(self.shape(2))
					} else {
						None
					},
					value: Value::Expr(self.expr(4)),
				}
			}
			7 => StmtKind::Assign {
				targets: Targets { names: vec![self.ident()], parenthesized: false },
				shape: None,
				value: Value::Expr(self.expr(5)),
			},
			8 => StmtKind::If(self.conditional(depth)),
			9 => StmtKind::Cond(self.conditional(depth)),
			10 => StmtKind::Loop(self.looping(depth, false)),
			11 => StmtKind::Group { title: self.str_lit(), body: self.block(depth - 1) },
			12 => StmtKind::Let {
				pattern: self.pattern(2),
				value: Value::Loop(self.looping(depth, true)),
			},
			_ => StmtKind::Assign {
				targets: Targets { names: vec![self.ident()], parenthesized: false },
				shape: None,
				value: Value::Loop(self.looping(depth, false)),
			},
		};
		Stmt { annotations: self.annotations(), kind, span: self.builder.span() }
	}

	fn definition(&mut self) -> Definition {
		let kind = match self.rng.below(3) {
			0 => DefinitionKind::Model,
			1 => DefinitionKind::Layer,
			_ => DefinitionKind::Op,
		};
		let inputs = (0..self.rng.below(3))
			.map(|_| Input {
				annotations: self.annotations(),
				name: self.ident(),
				variadic: self.chance(20),
				shape: if self.chance(50) { Some(self.shape(2)) } else { None },
				optional: self.chance(20),
				span: self.builder.span(),
			})
			.collect();
		let semicolon = self.chance(50);
		let hparams = if semicolon {
			(0..self.rng.below(3))
				.map(|_| {
					let ty = if self.chance(70) { Some(self.ty(2)) } else { None };
					let default =
						if ty.is_none() || self.chance(40) { Some(self.expr(3)) } else { None };
					HyperParam { name: self.ident(), ty, default, span: self.builder.span() }
				})
				.collect()
		} else {
			Vec::new()
		};
		let outputs_parenthesized = self.chance(60);
		let count = if outputs_parenthesized { 1 + self.rng.below(3) } else { 1 };
		let outputs = (0..count)
			.map(|_| {
				let variadic = self.chance(10);
				Output {
					name: self.ident(),
					variadic,
					shape: if !variadic && self.chance(50) { Some(self.shape(2)) } else { None },
					span: self.builder.span(),
				}
			})
			.collect();
		let body =
			if kind != DefinitionKind::Op || self.chance(50) { Some(self.block(3)) } else { None };
		Definition {
			annotations: self.annotations(),
			kind,
			name: self.ident(),
			signature: Signature { inputs, semicolon, hparams, outputs, outputs_parenthesized },
			body,
			span: self.builder.span(),
		}
	}

	fn file(&mut self) -> File {
		let imports = (0..self.rng.below(3))
			.map(|_| Import {
				module: if self.chance(50) {
					Module::Path((0..1 + self.rng.below(3)).map(|_| self.ident()).collect())
				} else {
					Module::File(self.str_lit())
				},
				items: match self.rng.below(3) {
					0 => ImportItems::All,
					1 => ImportItems::Alias(self.ident()),
					_ => ImportItems::Names(
						(0..1 + self.rng.below(3)).map(|_| self.ident()).collect(),
					),
				},
				span: self.builder.span(),
			})
			.collect();
		let definitions = (0..1 + self.rng.below(3)).map(|_| self.definition()).collect();
		File { imports, definitions }
	}
}

#[test]
fn random_asts_round_trip_through_text() {
	let mut generator = Generator { rng: Lcg::new(0xf0_4d47), builder: Builder::new() };
	for _ in 0..random_iterations(500) {
		let file = generator.file();
		let text = format(&file, None);
		let mut map = SourceMap::new();
		let id = map.add("generated.sinnd", text.as_str());
		let mut diagnostics = Diagnostics::new();
		let parsed = parse(id, map.text(id), &mut diagnostics);
		assert!(
			!diagnostics.has_errors(),
			"{}\n{text}",
			crate::diag::render_all(&map, &diagnostics)
		);
		assert_eq!(dump_without_parens(&parsed.file), dump_without_parens(&file), "{text}");
		assert_eq!(format(&parsed.file, None), text);
		let source = FormatSource { text: &text, comments: &parsed.comments };
		assert_eq!(format(&parsed.file, Some(source)), text);
	}
}
