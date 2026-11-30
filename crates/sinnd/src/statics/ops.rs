//! Operators and builtin functions on static values (spec §6.4): arithmetic with checked
//! integers and deterministic floats, comparisons and logic with undecidable results for
//! symbolic dims, tuple and shape indexing and slicing (spec §11), iteration, and the shape and
//! tuple helpers.

use super::eval::MathFunction;
use super::math;
use super::symbolic::ArithError;
use super::{EvalErrorKind, Int, MAX_TUPLE_LENGTH, RangeValue, ShapeValue, Value};
use crate::ast::{BinaryOp, UnaryOp};
use std::cmp::Ordering;

pub(super) type OpResult<T> = Result<T, EvalErrorKind>;

/// Writes a value as an operand in a message: symbolic sums in parentheses.
fn operand(value: &Value) -> String {
	let text = value.to_string();
	match value {
		Value::Int(Int::Symbolic(_)) if text.contains(' ') => format!("({text})"),
		_ => text,
	}
}

fn arith_error(error: ArithError, operation: String) -> EvalErrorKind {
	EvalErrorKind::Arith { error, operation: format!("`{operation}`") }
}

fn invalid(operator: &str, operands: &[&Value]) -> EvalErrorKind {
	EvalErrorKind::InvalidOperands {
		operator: operator.to_owned(),
		operands: operands.iter().map(|value| value.to_string()).collect(),
	}
}

pub(super) fn type_mismatch(context: &str, expected: &str, found: &Value) -> EvalErrorKind {
	EvalErrorKind::TypeMismatch {
		context: context.to_owned(),
		expected: expected.to_owned(),
		found: found.to_string(),
	}
}

pub(super) fn not_concrete(context: &str, found: &impl ToString) -> EvalErrorKind {
	EvalErrorKind::NotConcrete { context: context.to_owned(), found: found.to_string() }
}

/// A number: an `int` (possibly symbolic) or a `float`.
enum Number<'v> {
	Int(&'v Int),
	Float(Option<f64>),
}

fn number(value: &Value) -> Option<Number<'_>> {
	match value {
		Value::Int(value) => Some(Number::Int(value)),
		Value::Float(value) => Some(Number::Float(*value)),
		_ => None,
	}
}

/// spec §5.2: int-to-float; a symbolic int gives a float not known before run time.
fn to_float(number: &Number<'_>) -> Option<f64> {
	match number {
		Number::Int(Int::Concrete(value)) => Some(*value as f64),
		Number::Int(_) => None,
		Number::Float(value) => *value,
	}
}

/// Floored remainder of floats with the sign of `b` (spec §6.4).
fn float_rem(a: f64, b: f64) -> f64 {
	// `%` of `f64` is `fmod`, which is exact
	let remainder = a % b;
	if remainder != 0.0 && (remainder < 0.0) != (b < 0.0) { remainder + b } else { remainder }
}

/// Applies a binary operator to two static values. `&&` and `||` are evaluated with
/// short-circuit by the evaluator; here they combine evaluated operands.
///
/// @param[in] op - operator; `Juxtapose` is passed as `Mul`
/// @param[in] a - left operand
/// @param[in] b - right operand
pub(super) fn binary(op: BinaryOp, a: &Value, b: &Value) -> OpResult<Value> {
	if *a == Value::Unknown || *b == Value::Unknown {
		return Ok(unknown_binary(op, a, b));
	}
	match op {
		BinaryOp::Add
		| BinaryOp::Sub
		| BinaryOp::Mul
		| BinaryOp::Div
		| BinaryOp::FloorDiv
		| BinaryOp::Rem
		| BinaryOp::Pow => arithmetic(op, a, b),
		BinaryOp::Eq => Ok(Value::Bool(equal(a, b)?)),
		BinaryOp::NotEq(_) => Ok(Value::Bool(equal(a, b)?.map(|equal| !equal))),
		BinaryOp::Less | BinaryOp::LessEq(_) | BinaryOp::Greater | BinaryOp::GreaterEq(_) => {
			order(op, a, b)
		}
		BinaryOp::And | BinaryOp::Or => match (a, b) {
			(Value::Bool(x), Value::Bool(y)) => Ok(Value::Bool(logic(op == BinaryOp::And, *x, *y))),
			_ => Err(invalid(op.as_str(), &[a, b])),
		},
		// spec §8.1: dotted operators need a tensor operand
		_ => Err(EvalErrorKind::NotStatic { what: format!("`{}`", op.as_str()) }),
	}
}

/// The result of a binary operator with an unknown operand.
fn unknown_binary(op: BinaryOp, a: &Value, b: &Value) -> Value {
	let as_bool = |value: &Value| match value {
		Value::Bool(value) => *value,
		_ => None,
	};
	match op {
		BinaryOp::Eq
		| BinaryOp::NotEq(_)
		| BinaryOp::Less
		| BinaryOp::LessEq(_)
		| BinaryOp::Greater
		| BinaryOp::GreaterEq(_) => Value::Bool(None),
		BinaryOp::And | BinaryOp::Or => {
			Value::Bool(logic(op == BinaryOp::And, as_bool(a), as_bool(b)))
		}
		_ => Value::Unknown,
	}
}

/// Kleene logic: `None` is undecidable.
pub(super) fn logic(and: bool, a: Option<bool>, b: Option<bool>) -> Option<bool> {
	match (and, a, b) {
		(true, Some(false), _) | (true, _, Some(false)) => Some(false),
		(false, Some(true), _) | (false, _, Some(true)) => Some(true),
		(_, Some(x), Some(y)) => Some(if and { x && y } else { x || y }),
		_ => None,
	}
}

fn arithmetic(op: BinaryOp, a: &Value, b: &Value) -> OpResult<Value> {
	let (Some(x), Some(y)) = (number(a), number(b)) else {
		return Err(invalid(op.as_str(), &[a, b]));
	};
	if let (Number::Int(x), Number::Int(y)) = (&x, &y) {
		let result = match op {
			BinaryOp::Add => x.add(y),
			BinaryOp::Sub => x.sub(y),
			BinaryOp::Mul => x.mul(y),
			BinaryOp::Div => x.exact_div(y),
			BinaryOp::FloorDiv => x.floor_div(y),
			BinaryOp::Rem => x.rem(y),
			_ => x.pow(y),
		};
		return result.map(Value::Int).map_err(|error| {
			arith_error(error, format!("{} {} {}", operand(a), op.as_str(), operand(b)))
		});
	}
	let (Some(x), Some(y)) = (to_float(&x), to_float(&y)) else { return Ok(Value::Float(None)) };
	// spec §6.4: static float arithmetic follows IEEE 754
	Ok(Value::Float(Some(match op {
		BinaryOp::Add => x + y,
		BinaryOp::Sub => x - y,
		BinaryOp::Mul => x * y,
		BinaryOp::Div => x / y,
		BinaryOp::FloorDiv => (x / y).floor(),
		BinaryOp::Rem => float_rem(x, y),
		_ => math::pow(x, y),
	})))
}

/// Decides `a == b`; `None` if undecidable.
pub(super) fn equal(a: &Value, b: &Value) -> OpResult<Option<bool>> {
	Ok(match (a, b) {
		(Value::Unknown, _) | (_, Value::Unknown) => None,
		(Value::Tensor(_) | Value::Layer(_), _) | (_, Value::Tensor(_) | Value::Layer(_)) => {
			return Err(invalid("==", &[a, b]));
		}
		(Value::Int(x), Value::Int(y)) => x.equals(y),
		(Value::Int(_) | Value::Float(_), Value::Int(_) | Value::Float(_)) => {
			match (number(a).as_ref().and_then(to_float), number(b).as_ref().and_then(to_float)) {
				(Some(x), Some(y)) => Some(x == y),
				_ => None,
			}
		}
		(Value::Bool(x), Value::Bool(y)) => x.zip(*y).map(|(x, y)| x == y),
		(Value::Tuple(x), Value::Tuple(y)) => all_equal(x.iter().zip(y), x.len() == y.len())?,
		(Value::Shape(ShapeValue::Ranked(x)), Value::Shape(ShapeValue::Ranked(y))) => {
			if x.len() != y.len() {
				Some(false)
			} else {
				let pairs: Vec<_> = x.iter().zip(y).map(|(x, y)| x.equals(y)).collect();
				combine_equalities(pairs)
			}
		}
		(Value::Shape(_), Value::Shape(_)) => None,
		(Value::Range(x), Value::Range(y)) => combine_equalities(vec![
			x.start.equals(&y.start),
			x.step.equals(&y.step),
			x.stop.equals(&y.stop),
		]),
		_ => Some(a == b),
	})
}

fn all_equal<'v>(
	pairs: impl Iterator<Item = (&'v Value, &'v Value)>,
	same_length: bool,
) -> OpResult<Option<bool>> {
	if !same_length {
		return Ok(Some(false));
	}
	let mut equalities = Vec::new();
	for (x, y) in pairs {
		equalities.push(equal(x, y)?);
	}
	Ok(combine_equalities(equalities))
}

/// All equal: `true`; any different: `false`; otherwise undecidable.
fn combine_equalities(equalities: Vec<Option<bool>>) -> Option<bool> {
	if equalities.contains(&Some(false)) {
		Some(false)
	} else if equalities.iter().all(|e| *e == Some(true)) {
		Some(true)
	} else {
		None
	}
}

fn order(op: BinaryOp, a: &Value, b: &Value) -> OpResult<Value> {
	if *a == Value::Unknown || *b == Value::Unknown {
		return Ok(Value::Bool(None));
	}
	let (Some(x), Some(y)) = (number(a), number(b)) else {
		return Err(invalid(op.as_str(), &[a, b]));
	};
	let accepts = |ordering: Ordering| match op {
		BinaryOp::Less => ordering == Ordering::Less,
		BinaryOp::LessEq(_) => ordering != Ordering::Greater,
		BinaryOp::Greater => ordering == Ordering::Greater,
		_ => ordering != Ordering::Less,
	};
	if let (Number::Int(x), Number::Int(y)) = (&x, &y) {
		return Ok(Value::Bool(x.compare(y).map(accepts)));
	}
	Ok(Value::Bool(match (to_float(&x), to_float(&y)) {
		// IEEE 754: comparisons with NaN are false
		(Some(x), Some(y)) => Some(x.partial_cmp(&y).is_some_and(accepts)),
		_ => None,
	}))
}

/// Applies a prefix operator.
pub(super) fn unary(op: UnaryOp, value: &Value) -> OpResult<Value> {
	match (op, value) {
		(UnaryOp::Not, Value::Unknown) => Ok(Value::Bool(None)),
		(_, Value::Unknown) => Ok(Value::Unknown),
		(UnaryOp::Neg, Value::Int(x)) => x
			.neg()
			.map(Value::Int)
			.map_err(|error| arith_error(error, format!("-{}", operand(value)))),
		(UnaryOp::Neg, Value::Float(x)) => Ok(Value::Float(x.map(|x| -x))),
		(UnaryOp::Plus, Value::Int(_) | Value::Float(_)) => Ok(value.clone()),
		(UnaryOp::Not, Value::Bool(x)) => Ok(Value::Bool(x.map(|x| !x))),
		(UnaryOp::Sqrt, Value::Int(_) | Value::Float(_)) => {
			math_function(MathFunction::Sqrt, std::slice::from_ref(value))
		}
		_ => Err(invalid(op.as_str(), &[value])),
	}
}

/// Applies a math function of `std.core` to static arguments (spec §6.4).
pub(super) fn math_function(function: MathFunction, args: &[Value]) -> OpResult<Value> {
	let name = function.name();
	if args.contains(&Value::Unknown) {
		return Ok(Value::Unknown);
	}
	let numbers: Vec<Number<'_>> = args
		.iter()
		.map(|arg| number(arg).ok_or_else(|| type_mismatch(&format!("`{name}`"), "a number", arg)))
		.collect::<OpResult<_>>()?;
	let float = |index: usize| numbers.get(index).and_then(to_float);
	match (function, numbers.as_slice()) {
		(MathFunction::Abs, [Number::Int(x)]) => {
			x.abs().map(Value::Int).map_err(|error| arith_error(error, format!("abs({x})")))
		}
		(MathFunction::Min | MathFunction::Max, [Number::Int(x), Number::Int(y)]) => {
			let result = if function == MathFunction::Min { x.min(y) } else { x.max(y) };
			result.map(Value::Int).map_err(|error| arith_error(error, format!("{name}({x}, {y})")))
		}
		(MathFunction::Min | MathFunction::Max, [_, _]) => Ok(Value::Float(
			float(0)
				.zip(float(1))
				.map(|(x, y)| if function == MathFunction::Min { x.min(y) } else { x.max(y) }),
		)),
		(_, [_]) => Ok(Value::Float(float(0).map(|x| match function {
			MathFunction::Abs => x.abs(),
			MathFunction::Sqrt => x.sqrt(),
			MathFunction::Exp => math::exp(x),
			MathFunction::Log => math::log(x),
			MathFunction::Sin => math::sin(x),
			MathFunction::Cos => math::cos(x),
			MathFunction::Tanh => math::tanh(x),
			_ => math::sigmoid(x),
		}))),
		_ => Err(type_mismatch(&format!("`{name}`"), "one number", &Value::Tuple(args.to_vec()))),
	}
}

// --- indexing and iteration (spec §11) ---

/// One evaluated index of a tuple or shape.
pub(super) enum IndexArg {
	Single(Value),
	/// A range; `to_end` if its stop is written `end`, which is `_` for a shape of unknown rank.
	Slice {
		range: RangeValue,
		to_end: bool,
	},
}

fn concrete(value: &Int, context: &str) -> OpResult<i64> {
	value.concrete().ok_or_else(|| not_concrete(context, value))
}

/// Normalizes a negative index or slice bound against `length`.
fn from_end(index: i64, length: usize) -> i64 {
	if index < 0 { index.saturating_add(i64::try_from(length).unwrap_or(i64::MAX)) } else { index }
}

fn position(index: i64, length: usize, of: &'static str) -> OpResult<usize> {
	usize::try_from(from_end(index, length))
		.ok()
		.filter(|position| *position < length)
		.ok_or(EvalErrorKind::IndexOutOfRange { index, length, of })
}

/// Returns the positions selected by a concrete slice of a sequence of `length` elements.
fn slice_positions(range: &RangeValue, length: usize, of: &'static str) -> OpResult<Vec<usize>> {
	let step = concrete(&range.step, "the step of a slice")?;
	if step == 0 {
		return Err(EvalErrorKind::ZeroStep);
	}
	let start = from_end(concrete(&range.start, "a slice bound")?, length);
	let stop = from_end(concrete(&range.stop, "a slice bound")?, length);
	let out_of_range = || EvalErrorKind::SliceOutOfRange { range: range.to_string(), length, of };
	let limit = i64::try_from(length).unwrap_or(i64::MAX);
	if !(0..=limit).contains(&start) || !(0..=limit).contains(&stop) {
		return Err(out_of_range());
	}
	let mut positions = Vec::new();
	let mut index = start;
	while (step > 0 && index < stop) || (step < 0 && index > stop) {
		positions
			.push(usize::try_from(index).ok().filter(|p| *p < length).ok_or_else(out_of_range)?);
		index = index.saturating_add(step);
	}
	Ok(positions)
}

fn pick<T: Clone>(items: &[T], positions: &[usize]) -> Vec<T> {
	positions.iter().filter_map(|position| items.get(*position).cloned()).collect()
}

/// `base[index]` for a static tuple or a shape value.
pub(super) fn index(base: &Value, index: &IndexArg) -> OpResult<Value> {
	match (base, index) {
		(Value::Unknown, _) | (Value::Tuple(_), IndexArg::Single(Value::Unknown)) => {
			Ok(Value::Unknown)
		}
		(Value::Shape(_), IndexArg::Single(Value::Unknown)) => Ok(Value::Int(Int::Unknown)),
		(Value::Tuple(items), IndexArg::Single(Value::Int(i))) => {
			let i = concrete(i, "a tuple index")?;
			let position = position(i, items.len(), "a tuple")?;
			Ok(items.get(position).cloned().unwrap_or(Value::Nothing))
		}
		(Value::Tuple(items), IndexArg::Slice { range, .. }) => {
			Ok(Value::Tuple(pick(items, &slice_positions(range, items.len(), "a tuple")?)))
		}
		(Value::Shape(ShapeValue::Ranked(dims)), IndexArg::Single(Value::Int(i))) => {
			let i = concrete(i, "a shape index")?;
			let position = position(i, dims.len(), "a shape")?;
			Ok(Value::Int(dims.get(position).cloned().unwrap_or(Int::Unknown)))
		}
		(Value::Shape(ShapeValue::Ranked(dims)), IndexArg::Slice { range, .. }) => {
			Ok(Value::Shape(ShapeValue::Ranked(pick(
				dims,
				&slice_positions(range, dims.len(), "a shape")?,
			))))
		}
		(Value::Shape(ShapeValue::Unranked { head, tail }), IndexArg::Single(Value::Int(i))) => {
			Ok(Value::Int(match i {
				Int::Unknown => Int::Unknown,
				_ => unranked_dim(head, tail, concrete(i, "a shape index")?),
			}))
		}
		(Value::Shape(ShapeValue::Unranked { head, tail }), IndexArg::Slice { range, to_end }) => {
			// `S[k:end]` keeps what is known; other slices of an unknown rank are unknown
			let start = range.start.concrete().and_then(|s| usize::try_from(s).ok());
			Ok(Value::Shape(match start {
				Some(start) if range.step == Int::Concrete(1) && *to_end && start <= head.len() => {
					ShapeValue::Unranked { head: head[start..].to_vec(), tail: tail.clone() }
				}
				_ => ShapeValue::unknown(),
			}))
		}
		(Value::Tuple(_) | Value::Shape(_), IndexArg::Single(other)) => {
			Err(type_mismatch("an index", "an `int` or a range", other))
		}
		_ => Err(type_mismatch("indexing", "a tuple or a shape", base)),
	}
}

/// Dim `index` of a shape of unknown rank.
fn unranked_dim(head: &[Int], tail: &[Int], index: i64) -> Int {
	let dim = if index >= 0 {
		usize::try_from(index).ok().and_then(|i| head.get(i))
	} else {
		usize::try_from(from_end(index, tail.len())).ok().and_then(|i| tail.get(i))
	};
	dim.cloned().unwrap_or(Int::Unknown)
}

/// Returns the number of elements of a concrete range.
fn range_length(start: i64, step: i64, stop: i64) -> OpResult<usize> {
	if step == 0 {
		return Err(EvalErrorKind::ZeroStep);
	}
	let (start, step, stop) = (i128::from(start), i128::from(step), i128::from(stop));
	let span = if step > 0 { stop - start } else { start - stop };
	let count = if span <= 0 { 0 } else { (span + step.abs() - 1) / step.abs() };
	usize::try_from(count).ok().filter(|c| *c <= MAX_TUPLE_LENGTH).ok_or(EvalErrorKind::TooLong)
}

/// Returns the elements of an iterable: a tuple, a range or a shape of known rank (spec §12.5).
///
/// @param[in] value - iterable
/// @param[in] context - what iterates, for messages (e.g. "`for`")
pub fn elements(value: &Value, context: &str) -> OpResult<Vec<Value>> {
	match value {
		Value::Unknown => Err(not_concrete(&format!("the elements of {context}"), value)),
		Value::Tuple(items) => Ok(items.clone()),
		Value::Shape(ShapeValue::Ranked(dims)) => {
			Ok(dims.iter().cloned().map(Value::Int).collect())
		}
		Value::Shape(shape) => {
			Err(not_concrete(&format!("the rank of a shape in {context}"), shape))
		}
		Value::Range(range) => {
			let start = concrete(&range.start, &format!("the start of a range in {context}"))?;
			let step = concrete(&range.step, &format!("the step of a range in {context}"))?;
			let stop = concrete(&range.stop, &format!("the end of a range in {context}"))?;
			let count = range_length(start, step, stop)?;
			let mut items = Vec::with_capacity(count);
			let mut current = start;
			for _ in 0..count {
				items.push(Value::Int(Int::Concrete(current)));
				current = current.saturating_add(step);
			}
			Ok(items)
		}
		other => Err(type_mismatch(context, "a range or a tuple", other)),
	}
}

// --- builtin functions (spec §6.4) ---

/// `len(t)`
pub(super) fn len(value: &Value) -> OpResult<Value> {
	let count = |n: usize| Value::Int(Int::Concrete(i64::try_from(n).unwrap_or(i64::MAX)));
	match value {
		Value::Tuple(items) => Ok(count(items.len())),
		Value::Shape(ShapeValue::Ranked(dims)) => Ok(count(dims.len())),
		Value::Shape(ShapeValue::Unranked { .. }) | Value::Unknown => Ok(Value::Int(Int::Unknown)),
		Value::Range(range) => {
			if let (Some(start), Some(step), Some(stop)) =
				(range.start.concrete(), range.step.concrete(), range.stop.concrete())
			{
				return Ok(count(range_length(start, step, stop)?));
			}
			// a symbolic length is `max(stop - start, 0)` for a unit step
			let length = match range.step {
				Int::Concrete(1) => {
					range.stop.sub(&range.start).and_then(|n| n.max(&Int::Concrete(0)))
				}
				_ => Ok(Int::Unknown),
			};
			Ok(Value::Int(length.unwrap_or(Int::Unknown)))
		}
		other => Err(type_mismatch("`len`", "a tuple or a shape", other)),
	}
}

/// `prod(t)` or `sum(t)` of a tuple of numbers or of a shape.
pub(super) fn reduce(value: &Value, product: bool) -> OpResult<Value> {
	let name = if product { "`prod`" } else { "`sum`" };
	let items = match value {
		Value::Tuple(items) => items.clone(),
		Value::Shape(ShapeValue::Ranked(dims)) => dims.iter().cloned().map(Value::Int).collect(),
		Value::Shape(ShapeValue::Unranked { .. }) => return Ok(Value::Int(Int::Unknown)),
		Value::Unknown => return Ok(Value::Unknown),
		other => return Err(type_mismatch(name, "a shape or a tuple of numbers", other)),
	};
	if items.contains(&Value::Unknown) {
		return Ok(Value::Unknown);
	}
	let op = if product { BinaryOp::Mul } else { BinaryOp::Add };
	let mut result = Value::Int(Int::Concrete(i64::from(product)));
	for item in &items {
		if number(item).is_none() {
			return Err(type_mismatch(name, "a shape or a tuple of numbers", value));
		}
		result = arithmetic(op, &result, item)?;
	}
	Ok(result)
}

/// Converts a shape or a tuple of ints to a shape.
pub(super) fn as_dims(value: &Value, context: &str) -> OpResult<ShapeValue> {
	match value {
		Value::Shape(shape) => Ok(shape.clone()),
		Value::Unknown => Ok(ShapeValue::unknown()),
		Value::Tuple(items) => items
			.iter()
			.map(|item| match item {
				Value::Int(dim) => Ok(dim.clone()),
				Value::Unknown => Ok(Int::Unknown),
				_ => Err(type_mismatch(context, "a shape or a tuple of ints", value)),
			})
			.collect::<OpResult<Vec<_>>>()
			.map(ShapeValue::Ranked),
		other => Err(type_mismatch(context, "a shape or a tuple of ints", other)),
	}
}

/// `known(s)`: the shape without its `_` dims.
pub(super) fn known(value: &Value) -> OpResult<Value> {
	let keep = |dims: &[Int]| dims.iter().filter(|dim| !dim.is_unknown()).cloned().collect();
	Ok(Value::Shape(match as_dims(value, "`known`")? {
		ShapeValue::Ranked(dims) => ShapeValue::Ranked(keep(&dims)),
		ShapeValue::Unranked { head, tail } => {
			ShapeValue::Unranked { head: keep(&head), tail: keep(&tail) }
		}
	}))
}

/// `fill(s, v)`: `s` with its single `_` replaced by `v`, or `s` without `_`.
pub(super) fn fill(shape: &Value, dim: &Value) -> OpResult<Value> {
	let dim = match dim {
		Value::Int(dim) => dim,
		Value::Unknown => &Int::Unknown,
		other => return Err(type_mismatch("`fill`", "an `int` dim", other)),
	};
	let mut shape = as_dims(shape, "`fill`")?;
	let unknowns = match &shape {
		ShapeValue::Ranked(dims) => dims.iter().filter(|d| d.is_unknown()).count(),
		ShapeValue::Unranked { head, tail } => {
			head.iter().chain(tail).filter(|d| d.is_unknown()).count()
		}
	};
	if unknowns > 1 {
		return Err(EvalErrorKind::AmbiguousFill { unknowns });
	}
	let replace = |dims: &mut Vec<Int>| {
		for slot in dims.iter_mut().filter(|slot| slot.is_unknown()) {
			*slot = dim.clone();
		}
	};
	match &mut shape {
		ShapeValue::Ranked(dims) => replace(dims),
		ShapeValue::Unranked { head, tail } => {
			replace(head);
			replace(tail);
		}
	}
	Ok(Value::Shape(shape))
}

/// One dim of a shape aligned at its last dim (spec §6.4).
fn dim_from_end(shape: &ShapeValue, k: usize) -> Option<&Int> {
	let dims = match shape {
		ShapeValue::Ranked(dims) => dims,
		ShapeValue::Unranked { tail, .. } => tail,
	};
	dims.len().checked_sub(k).and_then(|i| dims.get(i))
}

/// spec §6.4: a missing dim or `1` takes the other dim, equal dims stay, two different concrete
/// dims are an error, everything else is `_`.
fn broadcast_dim(a: Option<&Int>, b: Option<&Int>) -> OpResult<Option<Int>> {
	Ok(match (a, b) {
		(None, other) | (other, None) => other.cloned(),
		(Some(Int::Concrete(1)), Some(other)) | (Some(other), Some(Int::Concrete(1))) => {
			Some(other.clone())
		}
		(Some(Int::Concrete(x)), Some(Int::Concrete(y))) if x != y => {
			return Err(EvalErrorKind::BroadcastMismatch { left: *x, right: *y });
		}
		(Some(x), Some(y)) if x.equals(y) == Some(true) => Some(x.clone()),
		_ => Some(Int::Unknown),
	})
}

/// `broadcast(s, t, ...)`
pub(super) fn broadcast(values: &[Value]) -> OpResult<Value> {
	let shapes: Vec<ShapeValue> =
		values.iter().map(|value| as_dims(value, "`broadcast`")).collect::<OpResult<_>>()?;
	broadcast_shapes(&shapes).map(Value::Shape)
}

/// Broadcasts shapes like NumPy (spec §6.4, §8.1).
///
/// @param[in] shapes - shapes to broadcast
pub fn broadcast_shapes(shapes: &[ShapeValue]) -> OpResult<ShapeValue> {
	let unranked_tail = shapes
		.iter()
		.filter_map(|shape| match shape {
			ShapeValue::Unranked { tail, .. } => Some(tail.len()),
			ShapeValue::Ranked(_) => None,
		})
		.min();
	let length = unranked_tail.unwrap_or_else(|| {
		shapes.iter().filter_map(|shape| shape.dims().map(<[Int]>::len)).max().unwrap_or(0)
	});
	let mut dims = Vec::with_capacity(length);
	for k in (1..=length).rev() {
		let mut dim = None;
		for shape in shapes {
			dim = broadcast_dim(dim.as_ref(), dim_from_end(shape, k))?;
		}
		dims.push(dim.unwrap_or(Int::Unknown));
	}
	Ok(match unranked_tail {
		Some(_) => ShapeValue::Unranked { head: Vec::new(), tail: dims },
		None => ShapeValue::Ranked(dims),
	})
}

/// `remove(s, axes)`: `s` without the dims at `axes` (an `int` or a tuple).
pub(super) fn remove(shape: &Value, axes: &Value) -> OpResult<Value> {
	let shape = as_dims(shape, "`remove`")?;
	let axes: Vec<i64> = match axes {
		Value::Unknown => return Ok(Value::Shape(ShapeValue::unknown())),
		Value::Int(axis) => vec![concrete(axis, "an axis of `remove`")?],
		Value::Tuple(items) => items
			.iter()
			.map(|item| match item {
				Value::Int(axis) => concrete(axis, "an axis of `remove`"),
				other => Err(type_mismatch("`remove`", "`int` axes", other)),
			})
			.collect::<OpResult<_>>()?,
		other => return Err(type_mismatch("`remove`", "an `int` or a tuple of ints", other)),
	};
	match shape {
		ShapeValue::Ranked(dims) => {
			let mut removed = Vec::with_capacity(axes.len());
			for &axis in &axes {
				let position = usize::try_from(from_end(axis, dims.len()))
					.ok()
					.filter(|p| *p < dims.len())
					.ok_or(EvalErrorKind::AxisOutOfRange { axis, rank: dims.len() })?;
				if removed.contains(&position) {
					return Err(EvalErrorKind::DuplicateAxis { axis });
				}
				removed.push(position);
			}
			let kept = dims
				.into_iter()
				.enumerate()
				.filter(|(i, _)| !removed.contains(i))
				.map(|(_, dim)| dim)
				.collect();
			Ok(Value::Shape(ShapeValue::Ranked(kept)))
		}
		ShapeValue::Unranked { mut head, mut tail } => {
			let mut sorted = axes.clone();
			sorted.sort_unstable();
			if let Some(pair) = sorted.windows(2).find(|pair| pair[0] == pair[1]) {
				return Err(EvalErrorKind::DuplicateAxis { axis: pair[0] });
			}
			// remove from the back so the positions of the others stay valid
			for &axis in sorted.iter().rev() {
				let (dims, position) = if axis >= 0 {
					(&mut head, usize::try_from(axis).ok())
				} else {
					let length = tail.len();
					(&mut tail, usize::try_from(from_end(axis, length)).ok())
				};
				match position.filter(|p| *p < dims.len()) {
					Some(position) => {
						dims.remove(position);
					}
					None => return Ok(Value::Shape(ShapeValue::unknown())),
				}
			}
			Ok(Value::Shape(ShapeValue::Unranked { head, tail }))
		}
	}
}

/// `zip(a, b, ...)`: a tuple of tuples; the arguments must have equal lengths.
pub(super) fn zip(values: &[Value]) -> OpResult<Value> {
	let columns: Vec<Vec<Value>> =
		values.iter().map(|value| elements(value, "`zip`")).collect::<OpResult<_>>()?;
	let lengths: Vec<usize> = columns.iter().map(Vec::len).collect();
	if lengths.windows(2).any(|pair| pair[0] != pair[1]) {
		return Err(EvalErrorKind::ZipLengths { lengths });
	}
	let length = lengths.first().copied().unwrap_or(0);
	Ok(Value::Tuple(
		(0..length)
			.map(|i| {
				Value::Tuple(columns.iter().filter_map(|column| column.get(i).cloned()).collect())
			})
			.collect(),
	))
}

/// `enumerate(t)`: a tuple of `(index, element)` pairs.
pub(super) fn enumerate(value: &Value) -> OpResult<Value> {
	let items = elements(value, "`enumerate`")?;
	Ok(Value::Tuple(
		items
			.into_iter()
			.enumerate()
			.map(|(i, item)| {
				let index = Value::Int(Int::Concrete(i64::try_from(i).unwrap_or(i64::MAX)));
				Value::Tuple(vec![index, item])
			})
			.collect(),
	))
}

/// `dims(a)` of an `array` value (spec §5.2): `[]` for a scalar, the nesting lengths otherwise.
pub(super) fn array_dims(value: &Value) -> OpResult<ShapeValue> {
	match value {
		Value::Int(_) | Value::Float(_) | Value::Bool(_) => Ok(ShapeValue::Ranked(Vec::new())),
		Value::Unknown => Ok(ShapeValue::unknown()),
		Value::Tuple(items) if items.contains(&Value::Unknown) => Ok(ShapeValue::unknown()),
		Value::Tuple(items) => {
			let mut inner: Option<ShapeValue> = None;
			for item in items {
				let dims = array_dims(item)?;
				match &inner {
					Some(first) if *first != dims => return Err(EvalErrorKind::NotRectangular),
					Some(_) => {}
					None => inner = Some(dims),
				}
			}
			let mut dims = vec![Int::Concrete(i64::try_from(items.len()).unwrap_or(i64::MAX))];
			if let Some(ShapeValue::Ranked(inner)) = inner {
				dims.extend(inner);
			}
			Ok(ShapeValue::Ranked(dims))
		}
		other => Err(type_mismatch("`dims`", "a tensor or an array", other)),
	}
}

/// `size(x, axis)` for the shape of `x`.
pub(super) fn size(shape: &ShapeValue, axis: &Value) -> OpResult<Value> {
	let axis = match axis {
		Value::Int(axis) => axis,
		Value::Unknown => return Ok(Value::Int(Int::Unknown)),
		other => return Err(type_mismatch("the axis of `size`", "an `int`", other)),
	};
	let axis = concrete(axis, "the axis of `size`")?;
	Ok(Value::Int(match shape {
		ShapeValue::Ranked(dims) => {
			let position = usize::try_from(from_end(axis, dims.len()))
				.ok()
				.filter(|p| *p < dims.len())
				.ok_or(EvalErrorKind::AxisOutOfRange { axis, rank: dims.len() })?;
			dims.get(position).cloned().unwrap_or(Int::Unknown)
		}
		ShapeValue::Unranked { head, tail } => unranked_dim(head, tail, axis),
	}))
}

/// `ifelse(c, a, b)`: an undecidable condition gives `a` if both are equal, `_` for two ints,
/// and an error otherwise.
pub(super) fn if_else(condition: &Value, a: &Value, b: &Value) -> OpResult<Value> {
	match condition {
		Value::Bool(Some(true)) => Ok(a.clone()),
		Value::Bool(Some(false)) => Ok(b.clone()),
		Value::Bool(None) | Value::Unknown if a == b => Ok(a.clone()),
		Value::Bool(None) | Value::Unknown => match (a, b) {
			(Value::Int(_), Value::Int(_)) => Ok(Value::Int(Int::Unknown)),
			_ => {
				Err(EvalErrorKind::Undecidable { context: "the condition of `ifelse`".to_owned() })
			}
		},
		other => Err(type_mismatch("the condition of `ifelse`", "a `bool`", other)),
	}
}
