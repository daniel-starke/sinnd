//! Unit tests of the static evaluator: expressions, builtins and `let ... = for` bodies over a
//! small test environment, the op body examples of spec §5.3, and random expressions whose
//! symbolic results must agree with concrete evaluation.

use super::*;
use crate::ast::{Stmt, StmtKind};
use crate::diag::Diagnostics;
use crate::parser::parse;
use crate::semantics::builtins::Builtin;
use crate::source::SourceMap;
use crate::testing::{Lcg, random_iterations};
use std::collections::BTreeMap;

/// Names bound to values; tensors have the shapes of `shapes`.
#[derive(Default)]
struct TestEnv {
	values: BTreeMap<String, Value>,
	shapes: Vec<ShapeValue>,
}

impl TestEnv {
	fn with(mut self, name: &str, value: Value) -> Self {
		self.values.insert(name.to_owned(), value);
		self
	}

	fn tensor(mut self, name: &str, shape: ShapeValue) -> Self {
		let handle = TensorRef(u32::try_from(self.shapes.len()).unwrap());
		self.shapes.push(shape);
		self.with(name, Value::Tensor(handle))
	}
}

impl Env for TestEnv {
	fn resolve(&mut self, name: &str) -> Resolved {
		if let Some(value) = self.values.get(name) {
			return Resolved::Value(value.clone());
		}
		if let Some(builtin) = Builtin::from_name(name) {
			return Resolved::Function(Function::Builtin(builtin));
		}
		match MathFunction::from_name(name) {
			Some(math) => Resolved::Function(Function::Math(math)),
			None => Resolved::NotFound,
		}
	}

	fn shape_of(&mut self, tensor: TensorRef) -> ShapeValue {
		self.shapes.get(tensor.0 as usize).cloned().unwrap_or_else(ShapeValue::unknown)
	}
}

fn int(value: i64) -> Value {
	Value::Int(Int::Concrete(value))
}

fn sym(name: &str) -> Int {
	Int::symbol(name)
}

fn ranked(dims: &[Int]) -> ShapeValue {
	ShapeValue::Ranked(dims.to_vec())
}

/// The default environment: symbols `N`, `T`, `H`, `W`, `D = 768`, `heads = 12`, a tensor `x` of
/// shape `[N, T, 768]`, `u` of unknown shape and `xs = (x, y)` with `y: [N, 5, 768]`.
fn env() -> TestEnv {
	let x = ranked(&[sym("N"), sym("T"), Int::Concrete(768)]);
	let y = ranked(&[sym("N"), Int::Concrete(5), Int::Concrete(768)]);
	let mut env = TestEnv::default()
		.with("N", Value::Int(sym("N")))
		.with("T", Value::Int(sym("T")))
		.with("H", Value::Int(Int::parameter("H")))
		.with("W", Value::Int(Int::parameter("W")))
		.with("D", int(768))
		.with("heads", int(12))
		.tensor("x", x)
		.tensor("y", y)
		.tensor("u", ShapeValue::unknown());
	let xs = Value::Tuple(vec![env.values["x"].clone(), env.values["y"].clone()]);
	env = env.with("xs", xs).with("absent", Value::Nothing);
	env
}

/// Parses statements inside a layer body.
fn statements(text: &str) -> Vec<Stmt> {
	let indented: String = text.lines().map(|line| format!("    {line}\n")).collect();
	let source = format!("layer L() -> y {{\n{indented}}}\n");
	let mut map = SourceMap::new();
	let id = map.add("t.sinnd", source.clone());
	let mut diagnostics = Diagnostics::new();
	let parsed = parse(id, &source, &mut diagnostics);
	assert!(!diagnostics.has_errors(), "syntax errors in {text:?}: {diagnostics:?}");
	parsed.file.definitions.into_iter().next().and_then(|d| d.body).unwrap().stmts
}

/// Runs static statements and returns the evaluator's binding of `r` and the warnings.
fn run_in(env: &mut TestEnv, text: &str) -> Result<(Value, Vec<EvalWarning>), EvalErrorKind> {
	let stmts = statements(text);
	let mut evaluator = Evaluator::new(env);
	evaluator.block(&stmts).map_err(|error| error.kind)?;
	let value = evaluator.lookup("r").cloned().unwrap_or(Value::Nothing);
	Ok((value, evaluator.take_warnings()))
}

fn run(text: &str) -> Result<Value, EvalErrorKind> {
	run_in(&mut env(), text).map(|(value, _)| value)
}

/// Evaluates one expression.
fn eval(expr: &str) -> Result<Value, EvalErrorKind> {
	run(&format!("let r = {expr}"))
}

#[track_caller]
fn shows(expr: &str, expected: &str) {
	match eval(expr) {
		Ok(value) => assert_eq!(value.to_string(), expected, "{expr}"),
		Err(error) => panic!("{expr}: {error}"),
	}
}

#[track_caller]
fn fails(expr: &str, expected: &str) {
	match eval(expr) {
		Ok(value) => panic!("{expr} gave {value}"),
		Err(error) => assert_eq!(error.to_string(), expected, "{expr}"),
	}
}

#[test]
fn integer_arithmetic_6_4() {
	shows("1 + 2 * 3", "7");
	shows("2^10", "1024");
	// spec §8.3: `2^2heads` is `2^(2heads)`
	shows("2^2heads", "16777216");
	shows("-7 ÷ 2", "-4");
	shows("div(-7, 2)", "-4");
	shows("cdiv(7, 2)", "4");
	shows("cdiv(-7.5, 2)", "-3.0");
	// spec §6.4: `floor` rounds a float down to an `int`
	shows("floor(2.7)", "2");
	shows("floor(-2.5)", "-3");
	shows("floor(7)", "7");
	shows("floor(14 * 37.1 / 37)", "14");
	shows("floor(2H)", "2H");
	fails("floor(1.0e30)", "`floor(1000000000000000000000000000000)` overflows a 64-bit integer");
	fails("round(inf)", "`round(inf)` overflows a 64-bit integer");
	// spec §6.4: `ceil` and `round` (half to even) give an `int`, `sign` keeps the type
	shows("ceil(2.1)", "3");
	shows("ceil(-2.5)", "-2");
	shows("round(2.5)", "2");
	shows("round(3.5)", "4");
	shows("round(-2.6)", "-3");
	shows("round(T * 0.5)", "_");
	shows("sign(-3)", "-1");
	shows("sign(0)", "0");
	shows("sign(2.5)", "1.0");
	shows("sign(-0.5)", "-1.0");
	shows("sign(0.0)", "0.0");
	shows("sign(T - 1.5)", "sign(T - 1.5)");
	shows("-7 % 3", "2");
	shows("7 % -3", "-2");
	shows("12 / 4", "3");
	shows("2H", "2H");
	shows("4D", "3072");
	fails("7 / 2", "`7 / 2` does not divide exactly");
	fails("1 ÷ 0", "division by zero in `1 ÷ 0`");
	fails("H % 0", "division by zero in `H % 0`");
	fails("9223372036854775807 + 1", "`9223372036854775807 + 1` overflows a 64-bit integer");
	fails("2^-1", "the integer power `2 ^ -1` has a negative exponent");
	assert_eq!(
		EvalErrorKind::Arith { error: ArithError::NegativeExponent, operation: String::new() }
			.help(),
		Some("use a float base for a negative exponent, e.g. `2.0^-i`")
	);
}

#[test]
fn float_arithmetic_is_ieee_6_4() {
	shows("1 + 0.5", "1.5");
	shows("1 / 4.0", "0.25");
	shows("2.0^-2", "0.25");
	shows("-7.5 ÷ 2", "-4.0");
	shows("-7.0 % 3", "2.0");
	shows("1.0 / 0", "inf");
	shows("-inf", "-inf");
	shows("inf > 1e308", "true");
	shows("√4", "2.0");
	shows("sqrt(2) * sqrt(2) > 1.99", "true");
	shows("exp(0)", "1.0");
	shows("log(1)", "0.0");
	shows("tanh(0.0)", "0.0");
	shows("sigmoid(0)", "0.5");
	shows("atan(1) * 4", "3.141592653589793");
	shows("atan2(-1, 0)", "-1.5707963267948966");
	shows("atan2(0, -1)", "3.141592653589793");
	shows("abs(-3)", "3");
	shows("abs(-3.5)", "3.5");
	shows("min(2, 3)", "2");
	shows("max(2, 3.5)", "3.5");
}

#[test]
fn floats_of_symbolic_dims_stay_symbolic_7_4() {
	// spec §7.4: known at run time, shown as an expression with the parentheses it needs
	shows("1 / √T", "1.0 / sqrt(T)");
	shows("2.0 / (T - 1)", "2.0 / (T - 1)");
	shows("-(T * 0.5)", "-(T * 0.5)");
	shows("-(-(T * 0.5))", "T * 0.5");
	shows("2.0 ^ T ^ 0.5", "2.0 ^ T ^ 0.5");
	shows("(T ^ 2.0) ^ 0.5", "(T ^ 2.0) ^ 0.5");
	shows("T - (1.5 - T)", "T - (1.5 - T)");
	shows("T ÷ 2.0 + T % 1.5", "T ÷ 2.0 + T % 1.5");
	shows("max(T, 2.5) * -1.0", "max(T, 2.5) * -1.0");
	shows("atan2(T, 1)", "atan2(T, 1.0)");
	// ints stay ints, concrete floats stay concrete
	shows("T * 2", "2T");
	shows("2.0 * 3", "6.0");
	// comparisons of symbolic floats cannot be decided
	shows("1.0 / T < 1", "<undecidable bool>");
}

#[test]
fn comparisons_and_logic() {
	shows("1 < 2 && 2.5 >= 2", "true");
	shows("(1, :a) == (1, :a)", "true");
	shows("(1, 2) != (1, 2, 3)", "true");
	shows("\"a\" == \"b\"", "false");
	shows("nothing == nothing", "true");
	shows("T == T", "true");
	shows("T + 1 > T", "true");
	shows("T <= 1024", "<undecidable bool>");
	shows("T == N", "<undecidable bool>");
	// Kleene logic: a decided operand decides
	shows("T == N || true", "true");
	shows("false && T == N", "false");
	shows("!(T == N)", "<undecidable bool>");
	// short-circuit: the division is not evaluated
	shows("false && 1 / 0 == 1", "false");
	shows("[N, 3] == [N, 3]", "true");
	shows("[N, 3] == [N, 4]", "false");
}

#[test]
fn symbolic_dims_stay_symbolic_7_4() {
	shows("(H - 1) ÷ 2 + 1", "(H - 1) ÷ 2 + 1");
	shows("(H + 2 * 1 - 1 * (3 - 1) - 1) ÷ 2 + 1", "(H - 1) ÷ 2 + 1");
	shows("H / 2 * 2", "H");
	shows("N * T * D", "768N * T");
	shows("max(H, H + 1)", "H + 1");
	shows("D / heads", "64");
	fails(
		"(H + 1) / 2 - H / 2",
		"`(H / 2 + 1 / 2) - (H / 2)` gives no integer, so one of its `/` does not divide exactly",
	);
}

#[test]
fn tuples_shapes_and_slicing_11() {
	shows("(64, 128, 256)[1]", "128");
	shows("(64, 128, 256)[-1]", "256");
	shows("(64, 128, 256)[1:end]", "(128, 256)");
	shows("(1, 2, 3, 4, 5)[0:2:end]", "(1, 3, 5)");
	shows("(1, 2, 3)[2:-1:0]", "(3, 2)");
	shows("(1, 2, 3)[3:end]", "()");
	shows("(1, 2, 3)[0:-1]", "(1, 2)");
	shows("[N, T, D][1]", "T");
	shows("[N, T, D][0:2]", "[N, T]");
	shows("[N, _, D]", "[N, _, 768]");
	shows("[N, ..., D]", "[N, ..., 768]");
	fails("(1, 2)[2]", "index 2 is out of range for a tuple of 2 elements");
	fails("(1, 2)[-3]", "index -3 is out of range for a tuple of 2 elements");
	fails("[N, T][0:3]", "slice 0:3 is out of range for a shape of 2 elements");
	fails("(1, 2)[0:0:2]", "the step of a range cannot be 0");
	fails("(1, 2)[T]", "a tuple index must be concrete, found `T`");
	shows("len((1, 2, 3))", "3");
	shows("len([N, T])", "2");
	shows("len(0:3:10)", "4");
	shows("len(10:-3:0)", "4");
	shows("len(0:T)", "T");
	shows("len(0:H)", "max(0, H)");
	shows("len(xs)", "2");
}

#[test]
fn splats_into_shapes_7_1() {
	assert_eq!(run("let S = dims(x)\nlet r = [S..., 1]").unwrap().to_string(), "[N, T, 768, 1]");
	assert_eq!(run("let t = (1, 2)\nlet r = [t..., D]").unwrap().to_string(), "[1, 2, 768]");
	let text = "let S = dims(x)\nlet a = S[0:1]\nlet b = S[2:end]\nlet r = [a..., heads, b...]";
	assert_eq!(run(text).unwrap().to_string(), "[N, 12, 768]");
	// an unknown shape keeps the known dims around the gap
	let gap = |shape: &str| run(&format!("let U = dims(u)\nlet r = {shape}")).unwrap().to_string();
	assert_eq!(gap("[1, U..., 2]"), "[1, ..., 2]");
	assert_eq!(gap("[1, U..., 2, U..., 3]"), "[1, ..., 3]");
}

#[test]
fn builtin_functions_6_4() {
	shows("prod([N, T, 2])", "2N * T");
	shows("sum((1, 2.5))", "3.5");
	shows("prod(())", "1");
	shows("sum(dims(u))", "_");
	shows("known([N, _, 3])", "[N, 3]");
	shows("fill([N, _, 3], 7)", "[N, 7, 3]");
	shows("fill([N, 3], 7)", "[N, 3]");
	fails("fill([_, _], 7)", "`fill` needs a shape with at most one `_` dim, found 2");
	shows("size(x, 1)", "T");
	shows("size(x, -1)", "768");
	shows("size(u, 0)", "_");
	fails("size(x, 3)", "axis 3 is out of range for rank 3");
	shows("dims(x)", "[N, T, 768]");
	shows("dims(((1, 0), (0, 1), (2, 2)))", "[3, 2]");
	shows("dims(2.5)", "[]");
	fails("dims(((1, 0), (1,)))", "`dims` expects a rectangular nested tuple of numbers or bools");
	// spec §6.4: `spread` repeats one value, or half the values for `pads`
	shows("spread(3, 2)", "(3, 3)");
	shows("spread((3,), 3)", "(3, 3, 3)");
	shows("spread((1, 2), 2)", "(1, 2)");
	shows("spread((1, 2), 4)", "(1, 2, 1, 2)");
	shows("spread((1, 2, 3, 4), 4)", "(1, 2, 3, 4)");
	fails("spread((1, 2, 3), 4)", "`spread` expects 1, 2 or 4 values, found `(1, 2, 3)`");
	fails("spread((1, 2), 3)", "`spread` expects 1 or 3 values, found `(1, 2)`");
	shows("remove([N, T, D], 1)", "[N, 768]");
	shows("remove([N, T, D], (0, -1))", "[T]");
	fails("remove([N, T], (0, -2))", "axis -2 is given twice");
	fails("remove([N, T], 2)", "axis 2 is out of range for rank 2");
	shows("remove(dims(u), 0)", "[...]");
	shows("zip((1, 2), (:a, :b))", "((1, :a), (2, :b))");
	fails("zip((64, 128), (1, 2, 2))", "`zip` needs arguments of equal length, found lengths 2, 3");
	shows("enumerate((:a, :b))", "((0, :a), (1, :b))");
	shows("ifelse(-1 < 0, -1 + 3, -1)", "2");
	shows("ifelse(T == N, 1, 2)", "_");
	shows("ifelse(T == N, 1, 1)", "1");
	fails(
		"ifelse(T == N, :a, :b)",
		"the condition of `ifelse` depends on symbolic dims and cannot be decided",
	);
	shows("isnothing(absent)", "true");
	shows("isnothing(x)", "false");
}

#[test]
fn broadcast_follows_numpy_6_4() {
	shows("broadcast([N, 1, 3], [5, 3])", "[N, 5, 3]");
	shows("broadcast([3], [])", "[3]");
	shows("broadcast([N, T], [N, 1])", "[N, T]");
	shows("broadcast([T], [N])", "[_]");
	shows("broadcast([T], [4])", "[_]");
	shows("broadcast([_], [1])", "[_]");
	shows("broadcast([2, 3], dims(u))", "[...]");
	shows("broadcast([2, 3], [..., 1])", "[..., 3]");
	fails("broadcast([2, 3], [4, 3])", "dims 2 and 4 cannot be broadcast");
}

#[test]
fn let_for_builds_static_tuples_12_5() {
	// Permute (spec §5.3)
	let permute = "let S = dims(x)\nlet r = for p in (0, 2, 1) {\n    yield S[p]\n}";
	assert_eq!(run(permute).unwrap().to_string(), "(N, 768, T)");
	// several results destructure
	let pairs = "let (a, b) = for i in 0:3 {\n    yield (i, 2i)\n}\nlet r = (a, b)";
	assert_eq!(run(pairs).unwrap().to_string(), "((0, 1, 2), (0, 2, 4))");
	// nested loops, `if`, `group` and locals per iteration
	let nested = "let r = for i in 0:3 {\n    let k = 10i\n    if i % 2 == 0 {\n        let t = k\n    } else {\n        let t = -k\n    }\n    group \"g\" {\n        yield t\n    }\n}";
	assert_eq!(run(nested).unwrap().to_string(), "(0, -10, 20)");
	// an empty loop gives an empty tuple
	assert_eq!(run("let r = for i in 0:0 {\n    yield i\n}").unwrap().to_string(), "()");
	// iterating a shape and zip
	let zipped = "let r = for (w, s) in zip((64, 128), (1, 2)) {\n    yield w * s\n}";
	assert_eq!(run(zipped).unwrap().to_string(), "(64, 256)");
	assert_eq!(
		run("let r = for d in [N, 3] {\n    yield d + 1\n}").unwrap().to_string(),
		"(N + 1, 4)"
	);
	assert_eq!(
		run("let r = for i in 0:T {\n    yield i\n}").unwrap_err().to_string(),
		"the end of a range in `for` must be concrete, found `T`"
	);
	assert_eq!(
		run("let r = for i in 3 {\n    yield i\n}").unwrap_err().to_string(),
		"`for` expects a range or a tuple, found `3`"
	);
}

#[test]
fn op_body_examples_5_3() {
	// Conv with a symbolic H and a concrete W
	let mut conv_env = env().with("W", int(224));
	let conv = "let pad = (1, 1)\nlet stride = (2, 2)\nlet dilation = (1, 1)\nlet kernel = (3, 3)\nlet Ho = (H + 2 * pad[0] - dilation[0] * (kernel[0] - 1) - 1) ÷ stride[0] + 1\nlet Wo = (W + 2 * pad[1] - dilation[1] * (kernel[1] - 1) - 1) ÷ stride[1] + 1\nlet r = [Ho, Wo]";
	assert_eq!(run_in(&mut conv_env, conv).unwrap().0.to_string(), "[(H - 1) ÷ 2 + 1, 112]");
	// Reshape: an `_` is inferred, without `_` the shape stays
	let reshape = |shape: &str| {
		run(&format!(
			"let S = dims(x)\nlet shape = {shape}\nlet r = fill(shape, prod(S) / prod(known(shape)))"
		))
		.unwrap()
		.to_string()
	};
	assert_eq!(reshape("[N, T, heads, D / heads]"), "[N, T, 12, 64]");
	assert_eq!(reshape("[N, _, 768]"), "[N, T, 768]");
	assert_eq!(reshape("[_, 768]"), "[N * T, 768]");
	// Concat
	let concat = "let axis = 1\nlet S = dims(xs[0])\nlet a = ifelse(axis < 0, axis + len(S), axis)\nlet sizes = for x in xs {\n    yield size(x, a)\n}\nlet head = S[0:a]\nlet tail = S[a + 1:end]\nlet r = [head..., sum(sizes), tail...]";
	assert_eq!(run(concat).unwrap().to_string(), "[N, T + 5, 768]");
	// Split with an assertion that holds, one that fails and one that cannot be decided
	let split = |sizes: &str| {
		format!(
			"let sizes = {sizes}\nlet axis = -1\nlet S = dims(x)\nlet a = ifelse(axis < 0, axis + len(S), axis)\nassert sum(sizes) == S[a], \"the sizes must add up to the split dim\"\nlet head = S[0:a]\nlet tail = S[a + 1:end]\nlet r = for n in sizes {{\n    yield [head..., n, tail...]\n}}"
		)
	};
	let (value, warnings) = run_in(&mut env(), &split("(256, 512)")).unwrap();
	assert_eq!(value.to_string(), "([N, T, 256], [N, T, 512])");
	assert!(warnings.is_empty());
	assert_eq!(
		run(&split("(256, 256)")).unwrap_err().to_string(),
		"assertion failed: the sizes must add up to the split dim"
	);
}

#[test]
fn asserts_on_symbolic_dims_warn_12_9() {
	let (_, warnings) = run_in(&mut env(), "assert T <= 1024, \"too long\"").unwrap();
	assert!(matches!(
		warnings.as_slice(),
		[EvalWarning::UndecidableAssert { message: Some(m), .. }] if m == "too long"
	));
	assert_eq!(run("assert D % heads == 1").unwrap_err().to_string(), "assertion failed");
	assert!(run("assert D % heads == 0").is_ok());
}

#[test]
fn static_control_needs_concrete_values_7_4() {
	let error = run("if T > 3 {\n    let r = 1\n}").unwrap_err();
	assert_eq!(
		error.to_string(),
		"the condition of `if` depends on symbolic dims and cannot be decided"
	);
	assert_eq!(error.help(), Some("symbolic dims are known only at run time (spec §7.4)"));
	assert_eq!(run("if D > 3 {\n    let r = 1\n} else {\n    let r = 2\n}").unwrap(), int(1));
	assert_eq!(
		run("if D < 3 {\n    let r = 1\n} else if D == 768 {\n    let r = 2\n}").unwrap(),
		int(2)
	);
}

#[test]
fn errors_point_at_the_failing_expression() {
	let stmts = statements("let r = 1 + (2 / 0)");
	let mut env = env();
	let mut evaluator = Evaluator::new(&mut env);
	let error = evaluator.block(&stmts).unwrap_err();
	let StmtKind::Let { value: crate::ast::Value::Expr(expr), .. } = &stmts[0].kind else {
		panic!()
	};
	let crate::ast::ExprKind::Binary { rhs, .. } = &expr.kind else { panic!() };
	let crate::ast::ExprKind::Paren(inner) = &rhs.kind else { panic!() };
	assert_eq!(error.span, inner.span);
	fails("unknown + 1", "unknown name `unknown`");
	fails("len", "the function `len` without a call is no static value");
	fails("x'", "a transpose `'` is no static value");
	fails("(1, 2) + 1", "`+` cannot be applied to `(1, 2)` and `1`");
}

#[test]
fn step_budget_bounds_nested_loops() {
	let text = "let r = for i in 0:65536 {\n    let t = for j in 0:65536 {\n        yield j\n    }\n    yield i\n}";
	assert_eq!(run(text).unwrap_err(), EvalErrorKind::TooManySteps);
	assert_eq!(eval("len(0:100000)").unwrap_err(), EvalErrorKind::TooLong);
	assert_eq!(
		run("let r = for i in 0:100000 {\n    yield i\n}").unwrap_err(),
		EvalErrorKind::TooLong
	);
}

// --- random expressions ---

/// The shape symbols `N` and `T` (never negative), and the hyper-parameters `H` and `W`.
const SYMBOLS: &[&str] = &["N", "T", "H", "W"];

fn random_expr(lcg: &mut Lcg, depth: u32) -> String {
	if depth == 0 || lcg.below(4) == 0 {
		return match lcg.below(3) {
			0 => SYMBOLS[lcg.below(4) as usize].to_owned(),
			1 => (lcg.below(7) as i64 - 2).to_string(),
			_ => lcg.below(100).to_string(),
		};
	}
	let a = random_expr(lcg, depth - 1);
	let b = random_expr(lcg, depth - 1);
	match lcg.below(11) {
		0 => format!("({a} + {b})"),
		1 => format!("({a} - {b})"),
		2 => format!("({a} * {b})"),
		3 => format!("({a} / {b})"),
		4 => format!("({a} ÷ {b})"),
		5 => format!("({a} % {b})"),
		6 => format!("cdiv({a}, {b})"),
		7 => format!("min({a}, {b})"),
		8 => format!("max({a}, {b})"),
		9 => format!("abs({a})"),
		_ => format!("({a})^{}", lcg.below(3)),
	}
}

/// Symbolic evaluation followed by substitution must agree with concrete evaluation, and decided
/// equalities must hold for the concrete values (spec §7.3: the normal form is sound).
#[test]
fn random_symbolic_results_agree_with_concrete_ones() {
	let mut lcg = Lcg::new(42);
	for _ in 0..random_iterations(300) {
		let a = random_expr(&mut lcg, 4);
		let b = random_expr(&mut lcg, 3);
		let text = format!("let a = {a}\nlet b = {b}\nlet r = (a, b, a == b, a < b)");
		let values: Vec<i64> = SYMBOLS
			.iter()
			.enumerate()
			.map(|(index, _)| lcg.below(7) as i64 - if index < 2 { 0 } else { 2 })
			.collect();
		let mut concrete_env = TestEnv::default();
		for (name, value) in SYMBOLS.iter().zip(&values) {
			concrete_env = concrete_env.with(name, int(*value));
		}
		let symbolic = run_in(&mut env(), &text);
		let concrete = run_in(&mut concrete_env, &text);
		let (Ok((Value::Tuple(symbolic), _)), Ok((Value::Tuple(concrete), _))) =
			(&symbolic, &concrete)
		else {
			continue;
		};
		let lookup =
			|name: &str| SYMBOLS.iter().position(|s| *s == name).map(|i| Int::Concrete(values[i]));
		for index in 0..2 {
			let (Value::Int(s), Value::Int(c)) = (&symbolic[index], &concrete[index]) else {
				panic!("{text}")
			};
			if let Ok(substituted) = s.substitute(&lookup) {
				assert_eq!(substituted, *c, "{text} with {values:?}: {s}");
			}
		}
		for index in 2..4 {
			if let Value::Bool(Some(decided)) = symbolic[index] {
				assert_eq!(concrete[index], Value::Bool(Some(decided)), "{text} with {values:?}");
			}
		}
	}
}

/// Random statements never panic and stay within the step budget.
#[test]
fn random_expressions_do_not_panic() {
	let pieces = [
		"1",
		"T",
		"x",
		"xs",
		"(1, 2)",
		"[N, _]",
		"0:3",
		"end",
		"_",
		":a",
		"\"s\"",
		"2.5",
		"inf",
		"nothing",
		"true",
		"+",
		"-",
		"*",
		"/",
		"÷",
		"%",
		"^",
		"==",
		"<",
		"&&",
		"||",
		"!",
		"(",
		")",
		"[",
		"]",
		",",
		"len(",
		"size(",
		"fill(",
		"prod(",
		"zip(",
		"dims(",
		"remove(",
		"broadcast(",
		"min(",
		"sqrt(",
		"ifelse(",
		"...",
	];
	let mut lcg = Lcg::new(1);
	for _ in 0..random_iterations(2000) {
		let length = lcg.below(12) + 1;
		let mut expr = String::new();
		for _ in 0..length {
			expr.push_str(lcg.pick(&pieces).copied().unwrap_or("1"));
			expr.push(' ');
		}
		let source = format!("layer L() -> y {{\n    let r = {expr}\n}}\n");
		let mut map = SourceMap::new();
		let id = map.add("t.sinnd", source.clone());
		let mut diagnostics = Diagnostics::new();
		let parsed = parse(id, &source, &mut diagnostics);
		let Some(body) = parsed.file.definitions.into_iter().next().and_then(|d| d.body) else {
			continue;
		};
		let mut env = env();
		let mut evaluator = Evaluator::new(&mut env);
		let _ = evaluator.block(&body.stmts);
	}
}

/// Evaluates one expression in lenient mode, with `u` an unknown value.
fn eval_lenient(expr: &str) -> Result<Value, EvalErrorKind> {
	let stmts = statements(&format!("let r = {expr}"));
	let mut env = env().with("q", Value::Unknown);
	let mut evaluator = Evaluator::new(&mut env);
	evaluator.set_lenient(true);
	evaluator.set_opaque_dims(Some(0));
	evaluator.block(&stmts).map_err(|error| error.kind)?;
	Ok(evaluator.lookup("r").cloned().unwrap_or(Value::Nothing))
}

/// spec §2: in the definition view, values that need concrete or decidable inputs are unknown.
#[test]
fn lenient_mode_gives_unknown_values_2() {
	let shows_lenient = |expr: &str, expected: &str| {
		assert_eq!(eval_lenient(expr).map(|v| v.to_string()), Ok(expected.to_owned()), "{expr}");
	};
	fails("(1, 2, 3)[N]", "a tuple index must be concrete, found `N`");
	shows_lenient("(1, 2, 3)[N]", "<unknown>");
	shows_lenient("[N, T, 768][0:N]", "<unknown>");
	// spec §7.4: a written dim of unknown value is an opaque symbol, only `_` is unknown
	shows_lenient("[q, 2]", "[q, 2]");
	shows_lenient("[_, 2]", "[_, 2]");
	shows_lenient("[N, q...]", "[N, ...]");
	shows_lenient("q + 1", "<unknown>");
	shows_lenient("q == 1 || true", "true");
	shows_lenient("len(q)", "_");
	shows_lenient("isnothing(q)", "<undecidable bool>");
	shows_lenient("ifelse(N > 2, (1,), (2,))", "<unknown>");
	// the stop `end` of an unknown rank keeps the known dims, another unknown stop does not
	let unranked = Value::Shape(ShapeValue::Unranked { head: vec![sym("N")], tail: vec![] });
	let mut env = env().with("S", unranked);
	let stmts = statements("let a = S[0:end]\nlet b = S[0:len(S)]");
	let mut evaluator = Evaluator::new(&mut env);
	evaluator.set_lenient(true);
	evaluator.block(&stmts).unwrap();
	assert_eq!(evaluator.lookup("a").unwrap().to_string(), "[N, ...]");
	assert_eq!(evaluator.lookup("b").unwrap().to_string(), "[...]");
}
