//! Static evaluation (spec §6.4, §7.4): the values of static expressions with checked integer
//! arithmetic, IEEE 754 floats computed deterministically, symbolic dimensions in a sound normal
//! form, shapes, tuples and ranges, the builtin functions and the `let ... = for` loops that compute
//! static tuples (spec §12.5).
//!
//! The [`Evaluator`] works on the AST and asks an [`Env`] for everything outside static
//! expressions: names it has not bound itself, the shapes of tensors and the calls of
//! definitions. Shapes (M8) and elaboration (M9) provide the environments. Errors carry the span of
//! the expression; the caller turns them into diagnostics.

mod eval;
pub mod float;
pub mod math;
mod ops;
pub mod rational;
pub mod symbolic;

pub use eval::{
	CallArg, CallKind, Env, Evaluator, Function, LoopResult, MAX_STEPS, MathFunction, Resolved,
	TensorIndex, TensorOperator, concrete_int,
};
pub use float::{FloatExpr, FloatValue};
pub use ops::{broadcast_shapes, elements};
pub use symbolic::{ArithError, Int};

use crate::source::Span;
use std::fmt;

/// Most elements of a static tuple or range that is materialized.
pub const MAX_TUPLE_LENGTH: usize = 1 << 16;

/// A tensor, as a handle of the environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TensorRef(pub u32);

/// A layer value (template or shared instance, spec §9.2), as a handle of the environment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LayerRef(pub u32);

/// A static value, or a reference to a tensor or layer value that a static expression mentions
/// (`size(x, 0)`, `for x in xs`, `let enc = Encoder(; dim=256)`).
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
	Int(Int),
	/// Concrete, an expression of symbolic dims known at run time (spec §7.4), or unknown.
	Float(FloatValue),
	/// `None`: depends on symbolic or unknown dims and cannot be decided.
	Bool(Option<bool>),
	Str(String),
	/// `:name`, without the `:`.
	Symbol(String),
	Nothing,
	Tuple(Vec<Value>),
	Shape(ShapeValue),
	Range(RangeValue),
	Tensor(TensorRef),
	Layer(LayerRef),
	/// A static value that is not known before elaboration, e.g. a hyper-parameter of a definition
	/// checked on its own (spec §2, definition view).
	Unknown,
}

/// A shape value (spec §7.1).
#[derive(Debug, Clone, PartialEq)]
pub enum ShapeValue {
	/// Known rank.
	Ranked(Vec<Int>),
	/// Unknown rank: `head`, then any number of dims, then `tail` (`[..., D]`, or a tensor whose
	/// shape is not known at all).
	Unranked { head: Vec<Int>, tail: Vec<Int> },
}

/// `start:stop` or `start:step:stop`, half-open (spec §11).
#[derive(Debug, Clone, PartialEq)]
pub struct RangeValue {
	pub start: Int,
	pub step: Int,
	pub stop: Int,
}

impl ShapeValue {
	/// A shape about which nothing is known.
	pub fn unknown() -> ShapeValue {
		ShapeValue::Unranked { head: Vec::new(), tail: Vec::new() }
	}

	/// Returns the dims if the rank is known.
	pub fn dims(&self) -> Option<&[Int]> {
		match self {
			ShapeValue::Ranked(dims) => Some(dims),
			ShapeValue::Unranked { .. } => None,
		}
	}
}

impl Value {
	/// Returns `true` if the value is or contains a tensor or a layer value, which no annotation
	/// reads.
	pub(crate) fn holds_tensor_or_layer(&self) -> bool {
		match self {
			Value::Tensor(_) | Value::Layer(_) => true,
			Value::Tuple(items) => items.iter().any(Value::holds_tensor_or_layer),
			_ => false,
		}
	}

	/// Returns the concrete integer value.
	pub fn concrete_int(&self) -> Option<i64> {
		match self {
			Value::Int(value) => value.concrete(),
			_ => None,
		}
	}

	/// Names the kind of value for messages.
	pub fn kind(&self) -> &'static str {
		match self {
			Value::Int(_) => "int",
			Value::Float(_) => "float",
			Value::Bool(_) => "bool",
			Value::Str(_) => "string",
			Value::Symbol(_) => "symbol",
			Value::Nothing => "nothing",
			Value::Tuple(_) => "tuple",
			Value::Shape(_) => "shape",
			Value::Range(_) => "range",
			Value::Tensor(_) => "tensor",
			Value::Layer(_) => "layer value",
			Value::Unknown => "unknown value",
		}
	}
}

fn join<T: fmt::Display>(items: &[T]) -> String {
	items.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
}

impl fmt::Display for Value {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Value::Int(value) => write!(f, "{value}"),
			Value::Float(value) => write!(f, "{value}"),
			Value::Bool(Some(value)) => write!(f, "{value}"),
			Value::Bool(None) => f.write_str("<undecidable bool>"),
			Value::Str(value) => f.write_str(&crate::format::quote(value, false)),
			Value::Symbol(name) => write!(f, ":{name}"),
			Value::Nothing => f.write_str("nothing"),
			Value::Tuple(items) => match items.as_slice() {
				[single] => write!(f, "({single},)"),
				_ => write!(f, "({})", join(items)),
			},
			Value::Shape(shape) => write!(f, "{shape}"),
			Value::Range(range) => write!(f, "{range}"),
			Value::Tensor(_) => f.write_str("<tensor>"),
			Value::Layer(_) => f.write_str("<layer value>"),
			Value::Unknown => f.write_str("<unknown>"),
		}
	}
}

impl fmt::Display for ShapeValue {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			ShapeValue::Ranked(dims) => write!(f, "[{}]", join(dims)),
			ShapeValue::Unranked { head, tail } => {
				let mut parts: Vec<String> = head.iter().map(ToString::to_string).collect();
				parts.push("...".to_owned());
				parts.extend(tail.iter().map(ToString::to_string));
				write!(f, "[{}]", parts.join(", "))
			}
		}
	}
}

impl fmt::Display for RangeValue {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		let bound = |value: &Int| match value {
			Int::Symbolic(_) => format!("({value})"),
			_ => value.to_string(),
		};
		if self.step == Int::Concrete(1) {
			write!(f, "{}:{}", bound(&self.start), bound(&self.stop))
		} else {
			write!(f, "{}:{}:{}", bound(&self.start), bound(&self.step), bound(&self.stop))
		}
	}
}

/// What went wrong in a static evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum EvalErrorKind {
	/// An integer operation failed; `operation` shows it with its operand values, e.g. `` `7 / 2` ``.
	Arith {
		error: ArithError,
		operation: String,
	},
	/// An operator applied to values of the wrong kinds.
	InvalidOperands {
		operator: String,
		operands: Vec<String>,
	},
	/// A function argument or other value of the wrong type.
	TypeMismatch {
		context: String,
		expected: String,
		found: String,
	},
	/// A context that needs a concrete value (spec §7.4) found a symbolic or unknown one.
	NotConcrete {
		context: String,
		found: String,
	},
	/// A condition that must be decided (static `if`, spec §7.4) depends on symbolic dims.
	Undecidable {
		context: String,
	},
	IndexOutOfRange {
		index: i64,
		length: usize,
		of: &'static str,
	},
	SliceOutOfRange {
		range: String,
		length: usize,
		of: &'static str,
	},
	ZeroStep,
	/// Two concrete dims, neither `1`, that `broadcast` cannot combine (spec §6.4).
	BroadcastMismatch {
		left: i64,
		right: i64,
	},
	ZipLengths {
		lengths: Vec<usize>,
	},
	/// `fill` of a shape with more than one `_`.
	AmbiguousFill {
		unknowns: usize,
	},
	DuplicateAxis {
		axis: i64,
	},
	AxisOutOfRange {
		axis: i64,
		rank: usize,
	},
	/// `dims` of a ragged nested tuple.
	NotRectangular,
	/// A tuple or range longer than [`MAX_TUPLE_LENGTH`].
	TooLong,
	/// More evaluation steps than [`MAX_STEPS`].
	TooManySteps,
	/// `assert` with a false condition (spec §12.9).
	AssertFailed {
		message: Option<String>,
	},
	Destructure {
		names: usize,
		found: String,
	},
	/// A tensor or layer computation where a static value is needed.
	NotStatic {
		what: String,
	},
	UnknownName {
		name: String,
	},
	/// The environment reported a diagnostic already.
	Reported,
}

impl EvalErrorKind {
	/// Returns a help line for the error, if any.
	pub fn help(&self) -> Option<&'static str> {
		match self {
			EvalErrorKind::Arith { error: ArithError::InexactDivision, .. } => {
				Some("use `÷` for floor division")
			}
			EvalErrorKind::Arith { error: ArithError::NegativeExponent, .. } => {
				Some("use a float base for a negative exponent, e.g. `2.0^-i`")
			}
			EvalErrorKind::NotConcrete { .. } | EvalErrorKind::Undecidable { .. } => {
				Some("symbolic dims are known only at run time (spec §7.4)")
			}
			_ => None,
		}
	}
}

impl fmt::Display for EvalErrorKind {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			EvalErrorKind::Arith { error, operation } => match error {
				ArithError::Overflow => write!(f, "{operation} overflows a 64-bit integer"),
				ArithError::DivisionByZero => write!(f, "division by zero in {operation}"),
				ArithError::InexactDivision => write!(f, "{operation} does not divide exactly"),
				ArithError::NegativeExponent => {
					write!(f, "the integer power {operation} has a negative exponent")
				}
				ArithError::TooComplex => {
					write!(f, "the symbolic value of {operation} is too complex")
				}
				ArithError::NotAnInteger => write!(
					f,
					"{operation} gives no integer, so one of its `/` does not divide exactly"
				),
			},
			EvalErrorKind::InvalidOperands { operator, operands } => {
				let operands: Vec<_> = operands.iter().map(|o| format!("`{o}`")).collect();
				write!(f, "`{operator}` cannot be applied to {}", operands.join(" and "))
			}
			EvalErrorKind::TypeMismatch { context, expected, found } => {
				write!(f, "{context} expects {expected}, found `{found}`")
			}
			EvalErrorKind::NotConcrete { context, found } => {
				write!(f, "{context} must be concrete, found `{found}`")
			}
			EvalErrorKind::Undecidable { context } => {
				write!(f, "{context} depends on symbolic dims and cannot be decided")
			}
			EvalErrorKind::IndexOutOfRange { index, length, of } => {
				write!(f, "index {index} is out of range for {of} of {length} elements")
			}
			EvalErrorKind::SliceOutOfRange { range, length, of } => {
				write!(f, "slice {range} is out of range for {of} of {length} elements")
			}
			EvalErrorKind::ZeroStep => f.write_str("the step of a range cannot be 0"),
			EvalErrorKind::BroadcastMismatch { left, right } => {
				write!(f, "dims {left} and {right} cannot be broadcast")
			}
			EvalErrorKind::ZipLengths { lengths } => {
				write!(f, "`zip` needs arguments of equal length, found lengths {}", join(lengths))
			}
			EvalErrorKind::AmbiguousFill { unknowns } => {
				write!(f, "`fill` needs a shape with at most one `_` dim, found {unknowns}")
			}
			EvalErrorKind::DuplicateAxis { axis } => write!(f, "axis {axis} is given twice"),
			EvalErrorKind::AxisOutOfRange { axis, rank } => {
				write!(f, "axis {axis} is out of range for rank {rank}")
			}
			EvalErrorKind::NotRectangular => {
				f.write_str("`dims` expects a rectangular nested tuple of numbers or bools")
			}
			EvalErrorKind::TooLong => {
				write!(f, "a static tuple or range has more than {MAX_TUPLE_LENGTH} elements")
			}
			EvalErrorKind::TooManySteps => {
				write!(f, "static evaluation takes more than {MAX_STEPS} steps")
			}
			EvalErrorKind::AssertFailed { message: Some(message) } => {
				write!(f, "assertion failed: {message}")
			}
			EvalErrorKind::AssertFailed { message: None } => f.write_str("assertion failed"),
			EvalErrorKind::Destructure { names, found } => {
				write!(f, "cannot destructure `{found}` into {names} names")
			}
			EvalErrorKind::NotStatic { what } => write!(f, "{what} is no static value"),
			EvalErrorKind::UnknownName { name } => write!(f, "unknown name `{name}`"),
			EvalErrorKind::Reported => f.write_str("error reported"),
		}
	}
}

/// An evaluation error at a span.
#[derive(Debug, Clone, PartialEq)]
pub struct EvalError {
	pub kind: EvalErrorKind,
	pub span: Span,
}

impl EvalError {
	pub fn new(kind: EvalErrorKind, span: Span) -> EvalError {
		EvalError { kind, span }
	}
}

impl fmt::Display for EvalError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "{}", self.kind)
	}
}

/// A finding that does not stop the evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum EvalWarning {
	/// An `assert` whose condition depends on symbolic dims and cannot be decided (spec §12.9).
	UndecidableAssert { span: Span, message: Option<String> },
}

#[cfg(test)]
mod tests;
