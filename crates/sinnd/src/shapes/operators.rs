//! Shapes of operators on tensors (spec §8.1, §8.2) and of tensor indexing (spec §11), with the
//! guard-rail messages of spec §8. The `std.core` ops the operators map to (spec §8.5) declare the
//! same rules for exporters.

use crate::ast::BinaryOp;
use crate::diag::{Code, Diagnostic};
use crate::source::Span;
use crate::statics::symbolic::Atom;
use crate::statics::{
	EvalErrorKind, Int, MathFunction, RangeValue, ShapeValue, TensorIndex, Value, broadcast_shapes,
};
use std::collections::BTreeSet;

/// An operand of a tensor operator.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Operand {
	Tensor(ShapeValue),
	/// A static scalar, a constant of shape `[]` (spec §8.5).
	Static,
	/// A value not known before elaboration: a static scalar or a tensor.
	Unknown,
}

impl Operand {
	fn shape(&self) -> Option<&ShapeValue> {
		match self {
			Operand::Tensor(shape) => Some(shape),
			_ => None,
		}
	}
}

/// A diagnostic is large, so errors are boxed.
type ShapeResult = Result<ShapeValue, Box<Diagnostic>>;

/// Returns the dotted spelling of an operator that broadcasts (spec §8.1).
fn dotted(op: BinaryOp) -> &'static str {
	match op {
		BinaryOp::Add => ".+",
		BinaryOp::Sub => ".-",
		_ => ".*",
	}
}

/// Returns `true` if two dims differ for the guard rails of `*` and the undotted `+` and `-`
/// (spec §8.1): they differ by a nonzero constant, or they are two different shape symbols of the
/// definition, which are distinct dims by intent even though they may be equal (spec §7.3).
fn guard_differ(a: &Int, b: &Int, symbols: &BTreeSet<String>) -> bool {
	let symbol = |dim: &Int| match dim {
		Int::Symbolic(poly) => match poly.as_atom() {
			Some(Atom::Symbol { name, .. }) if symbols.contains(name) => Some(name.clone()),
			_ => None,
		},
		_ => None,
	};
	a.equals(b) == Some(false) || matches!((symbol(a), symbol(b)), (Some(x), Some(y)) if x != y)
}

/// Returns `true` if two shapes differ for the guard rail of the undotted `+` and `-`.
fn shapes_differ(a: &ShapeValue, b: &ShapeValue, symbols: &BTreeSet<String>) -> bool {
	if super::conflict(a, b).is_some() {
		return true;
	}
	let (head_a, tail_a) = super::ends(a);
	let (head_b, tail_b) = super::ends(b);
	head_a.iter().zip(head_b).any(|(x, y)| guard_differ(x, y, symbols))
		|| tail_a.iter().rev().zip(tail_b.iter().rev()).any(|(x, y)| guard_differ(x, y, symbols))
}

/// The shape of a binary operator with at least one tensor operand.
///
/// @param[in] op - operator
/// @param[in] a - left operand
/// @param[in] b - right operand
/// @param[in] symbols - the shape symbols of the definition
/// @param[in] span - span of the operation
pub(super) fn binary(
	op: BinaryOp,
	a: &Operand,
	b: &Operand,
	symbols: &BTreeSet<String>,
	span: Span,
) -> ShapeResult {
	let unknown = Ok(ShapeValue::unknown());
	match op {
		// spec §8.1: undotted `+` and `-` need equal shapes, or a static scalar
		BinaryOp::Add | BinaryOp::Sub => match (a, b) {
			(Operand::Tensor(x), Operand::Tensor(y)) => equal_shapes(op, x, y, symbols, span),
			(Operand::Tensor(shape), _) | (_, Operand::Tensor(shape)) => Ok(shape.clone()),
			_ => unknown,
		},
		// spec §8.1: `*` of two tensors is a matrix product, with a static scalar a scaling
		BinaryOp::Mul => match (a, b) {
			(Operand::Tensor(x), Operand::Tensor(y)) => matmul(x, y, symbols, span),
			(Operand::Tensor(shape), Operand::Static)
			| (Operand::Static, Operand::Tensor(shape)) => Ok(shape.clone()),
			_ => unknown,
		},
		BinaryOp::Div => match (a, b) {
			(Operand::Tensor(shape), Operand::Static | Operand::Unknown) => Ok(shape.clone()),
			_ => unknown,
		},
		BinaryOp::DotAdd
		| BinaryOp::DotSub
		| BinaryOp::DotMul(_)
		| BinaryOp::DotDiv
		| BinaryOp::DotPow
		| BinaryOp::DotEq
		| BinaryOp::DotNotEq(_)
		| BinaryOp::DotLess
		| BinaryOp::DotLessEq(_)
		| BinaryOp::DotGreater
		| BinaryOp::DotGreaterEq(_)
		| BinaryOp::DotAnd
		| BinaryOp::DotOr => broadcast(op.as_str(), &[a, b], span),
		// static-only operators on tensors are reported by the static semantics
		_ => unknown,
	}
}

/// NumPy broadcasting of the operands of a dotted operator or function (spec §8.1).
fn broadcast(operator: &str, operands: &[&Operand], span: Span) -> ShapeResult {
	if operands.contains(&&Operand::Unknown) {
		return Ok(ShapeValue::unknown());
	}
	let shapes: Vec<ShapeValue> = operands
		.iter()
		.map(|operand| operand.shape().cloned().unwrap_or(ShapeValue::Ranked(Vec::new())))
		.collect();
	broadcast_shapes(&shapes).map_err(|error| {
		let shapes: Vec<String> = shapes.iter().map(ToString::to_string).collect();
		let mut diagnostic = Diagnostic::new(
			Code::BroadcastMismatch,
			span,
			format!("shapes {} of `{operator}` cannot be broadcast", shapes.join(" and ")),
		);
		if let EvalErrorKind::BroadcastMismatch { left, right } = error {
			diagnostic = diagnostic.with_note(format!(
				"dims {left} and {right} differ, and neither is 1 (aligned at the last dim)"
			));
		}
		Box::new(diagnostic)
	})
}

/// spec §8.1: `a + b` and `a - b` of two tensors need equal shapes; only the dotted operators
/// broadcast.
fn equal_shapes(
	op: BinaryOp,
	a: &ShapeValue,
	b: &ShapeValue,
	symbols: &BTreeSet<String>,
	span: Span,
) -> ShapeResult {
	if !shapes_differ(a, b, symbols) {
		return Ok(super::refine(a, b));
	}
	let operator = op.as_str();
	let dotted = dotted(op);
	let mut diagnostic = Diagnostic::new(
		Code::UndottedShapes,
		span,
		format!("shapes {a} {operator} {b} are not equal"),
	)
	.with_note(format!("`{operator}` needs tensors of equal shapes"));
	diagnostic = if broadcast_shapes(&[a.clone(), b.clone()]).is_ok() {
		diagnostic.with_help(format!("use `{dotted}` to broadcast"))
	} else {
		diagnostic
	};
	Err(Box::new(diagnostic))
}

/// One operand of a matrix product.
enum Factor {
	/// Rank 1: `[K]`.
	Vector(Int),
	/// Rank 2 or more: batch dims, then two matrix dims.
	Matrix {
		batch: ShapeValue,
		first: Int,
		second: Int,
	},
	/// Rank 1 or more, unknown which: only the last dim is known.
	Last(Int),
	Unknown,
}

fn factor(shape: &ShapeValue) -> Result<Factor, ()> {
	Ok(match shape {
		ShapeValue::Ranked(dims) => match dims.as_slice() {
			[] => return Err(()),
			[single] => Factor::Vector(single.clone()),
			[batch @ .., first, second] => Factor::Matrix {
				batch: ShapeValue::Ranked(batch.to_vec()),
				first: first.clone(),
				second: second.clone(),
			},
		},
		ShapeValue::Unranked { head, tail } => match tail.as_slice() {
			[] => Factor::Unknown,
			[single] => Factor::Last(single.clone()),
			[batch @ .., first, second] => Factor::Matrix {
				batch: ShapeValue::Unranked { head: head.clone(), tail: batch.to_vec() },
				first: first.clone(),
				second: second.clone(),
			},
		},
	})
}

/// spec §8.1: `a * b` contracts the last dim of `a` with the second-to-last dim of `b`, or with its
/// only dim if `b` has rank 1. Leading batch dims broadcast. A rank-1 `a` has no row dim.
fn matmul(a: &ShapeValue, b: &ShapeValue, symbols: &BTreeSet<String>, span: Span) -> ShapeResult {
	let incompatible = |note: String| {
		Box::new(
			Diagnostic::new(
				Code::MatMulShapes,
				span,
				format!("shapes {a} * {b} are not matmul-compatible"),
			)
			.with_note(note)
			.with_help("use `.*` for elementwise multiplication"),
		)
	};
	let scalar_note = || {
		"`*` of two tensors is a matrix product; a rank-0 tensor has no dim to contract".to_owned()
	};
	let left = factor(a).map_err(|()| incompatible(scalar_note()))?;
	let right = factor(b).map_err(|()| incompatible(scalar_note()))?;
	let left_last = match &left {
		Factor::Vector(k) | Factor::Last(k) | Factor::Matrix { second: k, .. } => Some(k),
		Factor::Unknown => None,
	};
	let right_contracted = match &right {
		Factor::Vector(k) | Factor::Matrix { first: k, .. } => Some(k),
		Factor::Last(_) | Factor::Unknown => None,
	};
	if let (Some(k), Some(contracted)) = (left_last, right_contracted)
		&& guard_differ(k, contracted, symbols)
	{
		let which = match right {
			Factor::Vector(_) => "the only dim",
			_ => "the second-to-last dim",
		};
		return Err(incompatible(format!(
			"`*` contracts the last dim of the left operand ({k}) with {which} of the right operand ({contracted})"
		)));
	}
	Ok(match (left, right) {
		(Factor::Vector(_), Factor::Vector(_)) => ShapeValue::Ranked(Vec::new()),
		(Factor::Matrix { batch, first, .. }, Factor::Vector(_)) => append(batch, &[first]),
		(Factor::Vector(_), Factor::Matrix { batch, second, .. }) => append(batch, &[second]),
		(
			Factor::Matrix { batch: left_batch, first, .. },
			Factor::Matrix { batch: right_batch, second, .. },
		) => {
			let batch =
				broadcast_shapes(&[left_batch.clone(), right_batch.clone()]).map_err(|_| {
					incompatible(format!(
						"the batch dims {left_batch} and {right_batch} cannot be broadcast"
					))
				})?;
			append(batch, &[first, second])
		}
		(Factor::Last(_), Factor::Matrix { second, .. }) => {
			ShapeValue::Unranked { head: Vec::new(), tail: vec![second] }
		}
		_ => ShapeValue::unknown(),
	})
}

fn append(shape: ShapeValue, dims: &[Int]) -> ShapeValue {
	match shape {
		ShapeValue::Ranked(mut all) => {
			all.extend_from_slice(dims);
			ShapeValue::Ranked(all)
		}
		ShapeValue::Unranked { head, mut tail } => {
			tail.extend_from_slice(dims);
			ShapeValue::Unranked { head, tail }
		}
	}
}

/// spec §8.1: `x'` swaps the last two dims and needs rank 2 or more.
///
/// @param[in] shape - shape of `x`
/// @param[in] span - span of the transpose
pub(super) fn transpose(shape: &ShapeValue, span: Span) -> ShapeResult {
	let swap = |dims: &[Int]| {
		let mut dims = dims.to_vec();
		let length = dims.len();
		dims.swap(length - 2, length - 1);
		dims
	};
	match shape {
		ShapeValue::Ranked(dims) if dims.len() >= 2 => Ok(ShapeValue::Ranked(swap(dims))),
		ShapeValue::Ranked(_) => Err(Box::new(
			Diagnostic::new(
				Code::TransposeRank,
				span,
				format!("`'` swaps the last two dims and needs rank 2 or more, found {shape}"),
			)
			.with_help("use `Unsqueeze` to add a dim, or `Permute` for other orders"),
		)),
		ShapeValue::Unranked { head, tail } if tail.len() >= 2 => {
			Ok(ShapeValue::Unranked { head: head.clone(), tail: swap(tail) })
		}
		ShapeValue::Unranked { .. } => Ok(ShapeValue::unknown()),
	}
}

/// A math function of `std.core` with a tensor argument (spec §6.4): elementwise, `min` and `max`
/// broadcast.
///
/// @param[in] function - the function
/// @param[in] operands - its arguments
/// @param[in] span - span of the call
pub(super) fn math(function: MathFunction, operands: &[Operand], span: Span) -> ShapeResult {
	match operands {
		[single] => Ok(single.shape().cloned().unwrap_or_else(ShapeValue::unknown)),
		_ => broadcast(function.name(), &operands.iter().collect::<Vec<_>>(), span),
	}
}

/// What one index does to an axis.
enum AxisIndex<'i> {
	Remove(&'i Value),
	Slice(&'i RangeValue),
	Keep,
}

fn invalid_index(span: Span, message: String) -> Box<Diagnostic> {
	Box::new(Diagnostic::new(Code::InvalidIndex, span, message))
}

/// The shape of `x[indices]` (spec §11): an index removes its axis, a range keeps it with the
/// length of the slice, `:` keeps it, `...` stands for the remaining axes and missing trailing
/// indices count as `:`.
///
/// @param[in] shape - shape of `x`
/// @param[in] indices - evaluated indices
/// @param[in] span - span of the indexing
pub(super) fn index(shape: &ShapeValue, indices: &[TensorIndex], span: Span) -> ShapeResult {
	let rests = indices.iter().filter(|index| **index == TensorIndex::Rest).count();
	if rests > 1 {
		return Err(invalid_index(span, "an index list has at most one `...`".to_owned()));
	}
	let rest = indices.iter().position(|index| *index == TensorIndex::Rest);
	let (before, after) = match rest {
		Some(rest) => (&indices[..rest], &indices[rest + 1..]),
		None => (indices, &indices[..0]),
	};
	let (before, after) = (axis_indices(before), axis_indices(after));
	match shape {
		ShapeValue::Ranked(dims) => {
			let count = before.len() + after.len();
			if count > dims.len() {
				return Err(invalid_index(
					span,
					format!("{count} indices for a tensor of rank {} ({shape})", dims.len()),
				));
			}
			let mut result = Vec::with_capacity(dims.len());
			for (position, dim) in dims.iter().enumerate() {
				let index = if position < before.len() {
					before.get(position)
				} else if position >= dims.len() - after.len() {
					after.get(position - (dims.len() - after.len()))
				} else {
					None
				};
				apply_axis(index.unwrap_or(&AxisIndex::Keep), dim, position, span, &mut result)?;
			}
			Ok(ShapeValue::Ranked(result))
		}
		ShapeValue::Unranked { head, tail } => {
			let mut new_head = Vec::new();
			for (position, (index, dim)) in before.iter().zip(head).enumerate() {
				apply_axis(index, dim, position, span, &mut new_head)?;
			}
			if before.len() > head.len() {
				// indices of axes in the unknown middle: what follows them is not known
				return Ok(ShapeValue::Unranked { head: new_head, tail: Vec::new() });
			}
			new_head.extend(head.iter().skip(before.len()).cloned());
			if rest.is_none() {
				// missing trailing indices count as `:`, so the tail stays
				return Ok(ShapeValue::Unranked { head: new_head, tail: tail.clone() });
			}
			if after.len() > tail.len() {
				return Ok(ShapeValue::Unranked { head: new_head, tail: Vec::new() });
			}
			let offset = tail.len() - after.len();
			let mut new_tail: Vec<Int> = tail[..offset].to_vec();
			for (k, index) in after.iter().enumerate() {
				if let Some(dim) = tail.get(offset + k) {
					let position = usize::MAX - (after.len() - k);
					apply_axis(index, dim, position, span, &mut new_tail)?;
				}
			}
			Ok(ShapeValue::Unranked { head: new_head, tail: new_tail })
		}
	}
}

fn axis_indices(indices: &[TensorIndex]) -> Vec<AxisIndex<'_>> {
	indices
		.iter()
		.map(|index| match index {
			TensorIndex::Single(value) => AxisIndex::Remove(value),
			TensorIndex::Slice { range, .. } => AxisIndex::Slice(range),
			TensorIndex::Full | TensorIndex::Rest => AxisIndex::Keep,
		})
		.collect()
}

/// Applies one index to an axis of size `dim` and pushes the resulting dim, if any.
fn apply_axis(
	index: &AxisIndex<'_>,
	dim: &Int,
	position: usize,
	span: Span,
	result: &mut Vec<Int>,
) -> Result<(), Box<Diagnostic>> {
	let axis = if position > usize::MAX / 2 {
		format!("axis {}", -super::axis(usize::MAX - position))
	} else {
		format!("axis {position}")
	};
	match index {
		AxisIndex::Keep => result.push(dim.clone()),
		AxisIndex::Remove(Value::Int(Int::Concrete(index))) => {
			if let Int::Concrete(size) = dim
				&& !(-*size..*size).contains(index)
			{
				return Err(invalid_index(
					span,
					format!("index {index} is out of range for {axis} of size {size}"),
				));
			}
		}
		AxisIndex::Remove(Value::Int(_) | Value::Unknown) => {}
		AxisIndex::Remove(other) => {
			return Err(Box::new(Diagnostic::new(
				Code::TypeMismatch,
				span,
				format!("an index of a tensor must be an `int` or a range, found `{other}`"),
			)));
		}
		AxisIndex::Slice(range) => result.push(slice_length(range, dim, &axis, span)?),
	}
	Ok(())
}

/// Returns the length of `start:step:stop` on an axis of size `dim`. Concrete bounds must lie
/// within `-dim..=dim` (spec §11).
fn slice_length(
	range: &RangeValue,
	dim: &Int,
	axis: &str,
	span: Span,
) -> Result<Int, Box<Diagnostic>> {
	let step = match range.step {
		Int::Concrete(0) => {
			return Err(invalid_index(span, "the step of a range cannot be 0".to_owned()));
		}
		Int::Concrete(step) => step,
		_ => return Ok(Int::Unknown),
	};
	// negative concrete bounds count from the end
	let bound = |value: &Int| -> Result<Int, Box<Diagnostic>> {
		if let (Int::Concrete(value), Int::Concrete(size)) = (value, dim)
			&& !(-*size..=*size).contains(value)
		{
			return Err(invalid_index(
				span,
				format!("slice {range} is out of range for {axis} of size {size}"),
			));
		}
		Ok(match value {
			Int::Concrete(value) if *value < 0 => {
				dim.add(&Int::Concrete(*value)).unwrap_or(Int::Unknown)
			}
			other => other.clone(),
		})
	};
	let start = bound(&range.start)?;
	let stop = bound(&range.stop)?;
	let span_length =
		if step > 0 { stop.sub(&start) } else { start.sub(&stop) }.unwrap_or(Int::Unknown);
	let length = match step.checked_abs() {
		Some(1) => span_length,
		Some(magnitude) => span_length.ceil_div(&Int::Concrete(magnitude)).unwrap_or(Int::Unknown),
		None => Int::Unknown,
	};
	Ok(match length {
		Int::Concrete(length) => Int::Concrete(length.max(0)),
		other => other,
	})
}
