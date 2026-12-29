//! Static float values (spec §6.4, §7.4): concrete IEEE 754 numbers, or expressions of symbolic
//! dims whose value is known only at run time, such as `2.0 / (W - 1)` or `1 / √T`.

use super::eval::MathFunction;
use super::math;
use super::symbolic::{ArithError, Int, MAX_SIZE, Poly};
use crate::ast::BinaryOp;
use crate::format::format_float;
use std::fmt;

/// A static `float`: concrete, symbolic (known at run time) or unknown.
#[derive(Debug, Clone, PartialEq)]
pub enum FloatValue {
	Concrete(f64),
	/// Computed from symbolic dims (spec §7.4): known at run time.
	Symbolic(FloatExpr),
	/// Computed from `_` dims or values unknown before elaboration.
	Unknown,
}

/// A float expression of symbolic dims, at most [`MAX_SIZE`] nodes.
#[derive(Debug, Clone, PartialEq)]
pub enum FloatExpr {
	/// An `int` of symbolic dims converted to `float` (spec §5.2).
	Dim(Poly),
	Constant(f64),
	Neg(Box<FloatExpr>),
	/// `+ - * / ÷ % ^`
	Binary(BinaryOp, Box<FloatExpr>, Box<FloatExpr>),
	/// A math function of `std.core` (spec §6.4).
	Call(MathFunction, Vec<FloatExpr>),
}

/// Floored remainder of floats with the sign of `b` (spec §6.4).
pub fn float_rem(a: f64, b: f64) -> f64 {
	// `%` of `f64` is `fmod`, which is exact
	let remainder = a % b;
	if remainder != 0.0 && (remainder < 0.0) != (b < 0.0) { remainder + b } else { remainder }
}

/// Applies an arithmetic operator (`+ - * / ÷ % ^`) to concrete floats (IEEE 754, spec §6.4).
fn concrete_binary(op: BinaryOp, x: f64, y: f64) -> f64 {
	match op {
		BinaryOp::Add => x + y,
		BinaryOp::Sub => x - y,
		BinaryOp::Mul => x * y,
		BinaryOp::Div => x / y,
		BinaryOp::FloorDiv => (x / y).floor(),
		BinaryOp::Rem => float_rem(x, y),
		_ => math::pow(x, y),
	}
}

/// Applies a math function to concrete arguments; `None` for a wrong argument count.
fn concrete_call(function: MathFunction, args: &[f64]) -> Option<f64> {
	Some(match (function, args) {
		(MathFunction::Min, [x, y]) => x.min(*y),
		(MathFunction::Max, [x, y]) => x.max(*y),
		(MathFunction::Atan2, [y, x]) => math::atan2(*y, *x),
		(MathFunction::Abs, [x]) => x.abs(),
		(MathFunction::Sqrt, [x]) => x.sqrt(),
		(MathFunction::Exp, [x]) => math::exp(*x),
		(MathFunction::Log, [x]) => math::log(*x),
		(MathFunction::Sin, [x]) => math::sin(*x),
		(MathFunction::Cos, [x]) => math::cos(*x),
		(MathFunction::Tanh, [x]) => math::tanh(*x),
		(MathFunction::Atan, [x]) => math::atan(*x),
		(MathFunction::Sigmoid, [x]) => math::sigmoid(*x),
		(MathFunction::Floor, [x]) => x.floor(),
		(MathFunction::Ceil, [x]) => x.ceil(),
		(MathFunction::Round, [x]) => x.round_ties_even(),
		(MathFunction::Sign, [x]) if x.is_nan() => *x,
		(MathFunction::Sign, [x]) => f64::from(i8::from(*x > 0.0) - i8::from(*x < 0.0)),
		_ => return None,
	})
}

impl FloatValue {
	/// Converts an `int` (spec §5.2): a symbolic int gives a symbolic float.
	pub fn from_int(int: &Int) -> FloatValue {
		match int {
			Int::Concrete(value) => FloatValue::Concrete(*value as f64),
			Int::Symbolic(poly) => FloatValue::Symbolic(FloatExpr::Dim(poly.clone())),
			Int::Unknown => FloatValue::Unknown,
		}
	}

	/// Returns the concrete value.
	pub fn concrete(&self) -> Option<f64> {
		match self {
			FloatValue::Concrete(value) => Some(*value),
			_ => None,
		}
	}

	fn expr(&self) -> Option<FloatExpr> {
		match self {
			FloatValue::Concrete(value) => Some(FloatExpr::Constant(*value)),
			FloatValue::Symbolic(expr) => Some(expr.clone()),
			FloatValue::Unknown => None,
		}
	}

	fn symbolic(expr: FloatExpr) -> Result<FloatValue, ArithError> {
		if expr.size() > MAX_SIZE {
			return Err(ArithError::TooComplex);
		}
		Ok(FloatValue::Symbolic(expr))
	}

	/// Applies an arithmetic operator (`+ - * / ÷ % ^`).
	pub fn binary(op: BinaryOp, a: &FloatValue, b: &FloatValue) -> Result<FloatValue, ArithError> {
		if let (FloatValue::Concrete(x), FloatValue::Concrete(y)) = (a, b) {
			return Ok(FloatValue::Concrete(concrete_binary(op, *x, *y)));
		}
		match (a.expr(), b.expr()) {
			(Some(x), Some(y)) => FloatValue::symbolic(FloatExpr::Binary(op, x.into(), y.into())),
			_ => Ok(FloatValue::Unknown),
		}
	}

	/// Negates.
	pub fn neg(&self) -> FloatValue {
		match self {
			FloatValue::Concrete(value) => FloatValue::Concrete(-value),
			FloatValue::Symbolic(FloatExpr::Neg(inner)) => FloatValue::Symbolic((**inner).clone()),
			FloatValue::Symbolic(expr) => FloatValue::Symbolic(FloatExpr::Neg(expr.clone().into())),
			FloatValue::Unknown => FloatValue::Unknown,
		}
	}

	/// Applies a math function; `None` for a wrong argument count.
	pub fn call(
		function: MathFunction,
		args: &[FloatValue],
	) -> Option<Result<FloatValue, ArithError>> {
		let concrete: Option<Vec<f64>> = args.iter().map(FloatValue::concrete).collect();
		if let Some(values) = concrete {
			return concrete_call(function, &values).map(|value| Ok(FloatValue::Concrete(value)));
		}
		concrete_call(function, &vec![0.0; args.len()])?;
		let exprs: Option<Vec<FloatExpr>> = args.iter().map(FloatValue::expr).collect();
		Some(match exprs {
			Some(exprs) => FloatValue::symbolic(FloatExpr::Call(function, exprs)),
			None => Ok(FloatValue::Unknown),
		})
	}
}

impl FloatExpr {
	/// Number of nodes, symbolic dims counted by their size.
	pub fn size(&self) -> usize {
		match self {
			FloatExpr::Dim(poly) => poly.size(),
			FloatExpr::Constant(_) => 1,
			FloatExpr::Neg(inner) => 1 + inner.size(),
			FloatExpr::Binary(_, a, b) => 1 + a.size() + b.size(),
			FloatExpr::Call(_, args) => 1 + args.iter().map(FloatExpr::size).sum::<usize>(),
		}
	}

	/// Binding strength as an operand: 1 sums, 2 products, 3 prefix minus, 4 powers, 5 primaries.
	fn precedence(&self) -> u8 {
		match self {
			FloatExpr::Dim(poly) if poly.as_atom().is_some() => 5,
			FloatExpr::Dim(_) => 1,
			FloatExpr::Constant(value) if value.is_sign_negative() => 3,
			FloatExpr::Constant(_) | FloatExpr::Call(..) => 5,
			FloatExpr::Neg(_) => 3,
			FloatExpr::Binary(BinaryOp::Add | BinaryOp::Sub, ..) => 1,
			FloatExpr::Binary(BinaryOp::Pow, ..) => 4,
			FloatExpr::Binary(..) => 2,
		}
	}

	fn write_operand(&self, f: &mut fmt::Formatter<'_>, at_least: u8) -> fmt::Result {
		if self.precedence() < at_least { write!(f, "({self})") } else { write!(f, "{self}") }
	}
}

/// Prints the expression in SiNND syntax, with the parentheses precedence needs.
impl fmt::Display for FloatExpr {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			FloatExpr::Dim(poly) => write!(f, "{poly}"),
			FloatExpr::Constant(value) => f.write_str(&format_float(*value)),
			FloatExpr::Neg(inner) => {
				f.write_str("-")?;
				inner.write_operand(f, 4)
			}
			FloatExpr::Binary(op, a, b) => {
				let own = self.precedence();
				// `^` groups to the right, the others to the left
				let (left, right) =
					if *op == BinaryOp::Pow { (own + 1, own) } else { (own, own + 1) };
				a.write_operand(f, left)?;
				write!(f, " {} ", op.as_str())?;
				b.write_operand(f, right)
			}
			FloatExpr::Call(function, args) => {
				write!(f, "{}(", function.name())?;
				for (index, arg) in args.iter().enumerate() {
					if index > 0 {
						f.write_str(", ")?;
					}
					write!(f, "{arg}")?;
				}
				f.write_str(")")
			}
		}
	}
}

impl fmt::Display for FloatValue {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			FloatValue::Concrete(value) => f.write_str(&format_float(*value)),
			FloatValue::Symbolic(expr) => write!(f, "{expr}"),
			FloatValue::Unknown => f.write_str("<unknown float>"),
		}
	}
}
