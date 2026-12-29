//! Static folding (interop §3.3 read backwards): the values of constants, small initializers and
//! the shape computations exporters write for symbolic dims (`Shape`, `Gather`, `Concat`,
//! arithmetic on `int64` scalars, ...) are computed at import time, with the symbolic dims of the
//! known shapes. Op inputs that SiNND takes as static values (`Reshape` shapes, `Squeeze` axes,
//! slice bounds, ...) read them, so `Reshape(x, Concat(Gather(Shape(x), 0), [64]))` imports as
//! `Reshape(x, [N, 64])`. Float computations of symbolic dims (`Cast` of a dim, then float
//! arithmetic and math functions) fold to static floats of symbolic dims (spec §7.4), so
//! `Mul(x, Div(2.0, Cast(Add(W, -1))))` imports as `x * (2.0 / (W - 1))`.

use super::attrs::Attr;
use super::tensor::{Elements, MAX_READ_VALUES, TensorData, element_count};
use sinnd::ast::BinaryOp;
use sinnd::statics::symbolic::Atom;
use sinnd::statics::{FloatExpr, FloatValue, Int, MathFunction, ShapeValue, Value};

/// One element of a folded tensor.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Item {
	Int(Int),
	Float(f64),
	/// A float of symbolic dims, known at run time (spec §7.4).
	SymbolicFloat(FloatExpr),
	Bool(bool),
}

/// A tensor whose value is known at import time, in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Folded {
	pub dims: Vec<usize>,
	pub items: Vec<Item>,
}

impl Folded {
	pub fn scalar(item: Item) -> Folded {
		Folded { dims: Vec::new(), items: vec![item] }
	}

	pub fn vector(items: Vec<Item>) -> Folded {
		Folded { dims: vec![items.len()], items }
	}

	pub fn from_data(data: &TensorData) -> Option<Folded> {
		let dims = data.dims.iter().map(|&d| usize::try_from(d).ok()).collect::<Option<_>>()?;
		let items = match &data.elements {
			Elements::Int(values) => values.iter().map(|&v| Item::Int(Int::Concrete(v))).collect(),
			Elements::Float(values) => values.iter().map(|&v| Item::Float(v)).collect(),
			Elements::Bool(values) => values.iter().map(|&v| Item::Bool(v)).collect(),
		};
		Some(Folded { dims, items })
	}

	pub fn rank(&self) -> usize {
		self.dims.len()
	}

	/// The integers of a tensor of rank 0 or 1; floats that are integers count.
	pub fn ints(&self) -> Option<Vec<Int>> {
		if self.rank() > 1 {
			return None;
		}
		self.items.iter().map(item_int).collect()
	}

	/// The single element of a scalar or one-element tensor.
	pub fn single(&self) -> Option<&Item> {
		match self.items.as_slice() {
			[item] => Some(item),
			_ => None,
		}
	}

	/// The value as a static value: a scalar for rank 0, nested tuples otherwise (spec §6.5).
	pub fn to_value(&self) -> Option<Value> {
		fn nest(dims: &[usize], items: &mut std::slice::Iter<'_, Item>) -> Option<Value> {
			match dims.split_first() {
				None => items.next().map(item_value),
				Some((&count, rest)) => {
					(0..count).map(|_| nest(rest, items)).collect::<Option<_>>().map(Value::Tuple)
				}
			}
		}
		nest(&self.dims, &mut self.items.iter())
	}
}

fn item_value(item: &Item) -> Value {
	match item {
		Item::Int(int) => Value::Int(int.clone()),
		Item::Float(float) => Value::Float(FloatValue::Concrete(*float)),
		Item::SymbolicFloat(expr) => Value::Float(FloatValue::Symbolic(expr.clone())),
		Item::Bool(flag) => Value::Bool(Some(*flag)),
	}
}

/// The float value of an item, symbolic for symbolic dims.
fn item_float_value(item: &Item) -> Option<FloatValue> {
	match item {
		Item::Int(int) => Some(FloatValue::from_int(int)),
		Item::SymbolicFloat(expr) => Some(FloatValue::Symbolic(expr.clone())),
		other => item_float(other).map(FloatValue::Concrete),
	}
}

/// An item of a float value; `None` if it is unknown.
fn float_item(value: FloatValue) -> Option<Item> {
	match value {
		FloatValue::Concrete(float) => Some(Item::Float(float)),
		FloatValue::Symbolic(expr) => Some(Item::SymbolicFloat(expr)),
		FloatValue::Unknown => None,
	}
}

/// The math function of an ONNX unary operator.
fn unary_function(op_type: &str) -> Option<MathFunction> {
	Some(match op_type {
		"Abs" => MathFunction::Abs,
		"Sqrt" => MathFunction::Sqrt,
		"Exp" => MathFunction::Exp,
		"Log" => MathFunction::Log,
		"Sin" => MathFunction::Sin,
		"Cos" => MathFunction::Cos,
		"Tanh" => MathFunction::Tanh,
		"Sigmoid" => MathFunction::Sigmoid,
		"Atan" => MathFunction::Atan,
		"Sign" => MathFunction::Sign,
		_ => return None,
	})
}

/// A unary operator on a float of symbolic dims (interop §3.3 read backwards); other items are
/// not folded. `Floor(Div(a, b))` is `a ÷ b`.
fn symbolic_unary(op_type: &str, item: &Item) -> Option<Item> {
	let Item::SymbolicFloat(expr) = item else { return None };
	let value = FloatValue::Symbolic(expr.clone());
	let result = match op_type {
		"Neg" => value.neg(),
		"Floor" => match expr {
			FloatExpr::Binary(BinaryOp::Div, a, b) => {
				FloatValue::Symbolic(FloatExpr::Binary(BinaryOp::FloorDiv, a.clone(), b.clone()))
			}
			_ => FloatValue::binary(BinaryOp::FloorDiv, &value, &FloatValue::Concrete(1.0)).ok()?,
		},
		_ => FloatValue::call(unary_function(op_type)?, &[value])?.ok()?,
	};
	float_item(result)
}

/// `(a - a % b) / b`, the form of `a ÷ b` in exports (interop §3.3), as `a ÷ b`.
fn floored_quotient(numerator: &Int, divisor: &Int) -> Option<Int> {
	let Int::Symbolic(poly) = numerator else { return None };
	poly.terms().find_map(|(monomial, _)| {
		let [(Atom::Rem(a, b), 1)] = monomial.factors() else { return None };
		let (a, b) = (Int::from_poly(a.clone()).ok()?, Int::from_poly(b.clone()).ok()?);
		let divisible = a.sub(&a.rem(&b).ok()?).ok()?;
		if b == *divisor && divisible == *numerator { a.floor_div(&b).ok() } else { None }
	})
}

/// The negated value; `-(-a ÷ b)`, the form of `cdiv(a, b)` in exports, as `cdiv(a, b)`.
fn negated(value: &Int) -> Option<Int> {
	if let Int::Symbolic(poly) = value
		&& let Some(Atom::FloorDiv(a, b)) = poly.as_atom()
	{
		let numerator = Int::from_poly(a.neg().ok()?).ok()?;
		return numerator.ceil_div(&Int::from_poly(b.clone()).ok()?).ok();
	}
	value.neg().ok()
}

fn item_int(item: &Item) -> Option<Int> {
	match item {
		Item::Int(int) => Some(int.clone()),
		Item::Float(float) if float.fract() == 0.0 && float.abs() < 9.0e15 => {
			Some(Int::Concrete(*float as i64))
		}
		_ => None,
	}
}

fn item_float(item: &Item) -> Option<f64> {
	match item {
		Item::Int(int) => int.concrete().map(|v| v as f64),
		Item::Float(float) => Some(*float),
		Item::SymbolicFloat(_) => None,
		Item::Bool(flag) => Some(f64::from(u8::from(*flag))),
	}
}

/// An axis in `0..rank`, counted from the end if negative.
pub(crate) fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
	let rank = i64::try_from(rank).ok()?;
	let axis = if axis < 0 { axis + rank } else { axis };
	(0..rank).contains(&axis).then_some(axis as usize)
}

fn concrete_ints(folded: Option<&Folded>) -> Option<Vec<i64>> {
	folded?.ints()?.iter().map(Int::concrete).collect()
}

/// The inputs of a node for folding.
pub(crate) struct FoldInputs<'a> {
	pub values: Vec<Option<&'a Folded>>,
	pub shapes: Vec<Option<&'a ShapeValue>>,
}

impl FoldInputs<'_> {
	fn value(&self, index: usize) -> Option<&Folded> {
		self.values.get(index).copied().flatten()
	}

	fn shape(&self, index: usize) -> Option<&ShapeValue> {
		self.shapes.get(index).copied().flatten()
	}
}

/// Folds one node of the default domain; `None` if its output is not known at import time.
///
/// @param[in] op_type - the operator
/// @param[in] inputs - the folded values and known shapes of the inputs
/// @param[in] attribute - the attributes by name
pub(crate) fn fold(
	op_type: &str,
	inputs: &FoldInputs<'_>,
	attribute: &dyn Fn(&str) -> Option<Attr>,
) -> Option<Folded> {
	let int_attr = |name: &str| match attribute(name) {
		Some(Attr::Int(value)) => Some(value),
		_ => None,
	};
	let folded = match op_type {
		"Constant" => constant(attribute)?,
		"Identity" => inputs.value(0)?.clone(),
		"Shape" => {
			let dims = inputs.shape(0)?.dims()?;
			let rank = i64::try_from(dims.len()).ok()?;
			let clamp = |value: i64| (if value < 0 { value + rank } else { value }).clamp(0, rank);
			let start = clamp(int_attr("start").unwrap_or(0)) as usize;
			let end = clamp(int_attr("end").unwrap_or(rank)) as usize;
			let items = dims.get(start..end.max(start))?.iter().cloned().map(Item::Int).collect();
			Folded::vector(items)
		}
		"Size" => {
			let dims = inputs.shape(0)?.dims()?;
			let mut size = Int::Concrete(1);
			for dim in dims {
				size = size.mul(dim).ok()?;
			}
			Folded::scalar(Item::Int(size))
		}
		"Gather" => {
			let data = inputs.value(0)?;
			let indices = inputs.value(1)?;
			if data.rank() != 1 || int_attr("axis").unwrap_or(0) != 0 || indices.rank() > 1 {
				return None;
			}
			let length = data.items.len();
			let mut items = Vec::with_capacity(indices.items.len());
			for index in indices.ints()? {
				let at = normalize_axis(index.concrete()?, length)?;
				items.push(data.items.get(at)?.clone());
			}
			Folded { dims: indices.dims.clone(), items }
		}
		"Concat" => {
			let mut items = Vec::new();
			for index in 0..inputs.values.len() {
				let part = inputs.value(index)?;
				if part.rank() != 1 {
					return None;
				}
				items.extend(part.items.iter().cloned());
			}
			if items.len() > MAX_READ_VALUES {
				return None;
			}
			Folded::vector(items)
		}
		"Unsqueeze" | "Squeeze" | "Reshape" | "Flatten" => {
			let data = inputs.value(0)?;
			let count = data.items.len();
			let dims = match op_type {
				"Unsqueeze" if data.rank() == 0 => vec![1],
				"Squeeze" if count == 1 => Vec::new(),
				"Flatten" => vec![1, count],
				"Reshape" => {
					let target = concrete_ints(inputs.value(1))?;
					match target.as_slice() {
						[] if count == 1 => Vec::new(),
						[-1] => vec![count],
						[n] if *n == count as i64 => vec![count],
						_ => return None,
					}
				}
				_ => return None,
			};
			Folded { dims, items: data.items.clone() }
		}
		"Slice" => {
			let data = inputs.value(0)?;
			if data.rank() != 1 {
				return None;
			}
			let starts = concrete_ints(inputs.value(1))?;
			let ends = concrete_ints(inputs.value(2))?;
			let axes = match inputs.value(3) {
				Some(axes) => concrete_ints(Some(axes))?,
				None => vec![0],
			};
			let steps = match inputs.value(4) {
				Some(steps) => concrete_ints(Some(steps))?,
				None => vec![1],
			};
			let (&[start], &[end], &[0 | -1], &[step]) =
				(starts.as_slice(), ends.as_slice(), axes.as_slice(), steps.as_slice())
			else {
				return None;
			};
			slice(&data.items, start, end, step).map(Folded::vector)?
		}
		"Cast" | "CastLike" => {
			let data = inputs.value(0)?;
			let target = match op_type {
				"Cast" => int_attr("to")?,
				_ => return Some(data.clone()),
			};
			cast(data, target)?
		}
		"Add" | "Sub" | "Mul" | "Div" | "Mod" | "Max" | "Min" | "Pow" => {
			binary(op_type, inputs.value(0)?, inputs.value(1)?, int_attr("fmod").unwrap_or(0))?
		}
		"Neg" | "Abs" => {
			let data = inputs.value(0)?;
			let items = data
				.items
				.iter()
				.map(|item| match item {
					Item::Int(int) if op_type == "Neg" => negated(int).map(Item::Int),
					Item::Int(int) => int.abs().ok().map(Item::Int),
					Item::Float(float) if op_type == "Neg" => Some(Item::Float(-float)),
					Item::Float(float) => Some(Item::Float(float.abs())),
					Item::SymbolicFloat(_) => symbolic_unary(op_type, item),
					Item::Bool(_) => None,
				})
				.collect::<Option<_>>()?;
			Folded { dims: data.dims.clone(), items }
		}
		"Sqrt" | "Exp" | "Log" | "Sin" | "Cos" | "Tanh" | "Sigmoid" | "Atan" | "Floor" => {
			let data = inputs.value(0)?;
			let items = data
				.items
				.iter()
				.map(|item| symbolic_unary(op_type, item))
				.collect::<Option<_>>()?;
			Folded { dims: data.dims.clone(), items }
		}
		"Range" => {
			let bounds: Vec<&Item> =
				(0..3).map(|index| inputs.value(index)?.single()).collect::<Option<_>>()?;
			let whole = |index: usize| item_int(bounds.get(index)?)?.concrete();
			let (start, limit, delta) = (whole(0)?, whole(1)?, whole(2)?);
			let float = bounds.iter().any(|item| matches!(item, Item::Float(_)));
			if delta == 0 {
				return None;
			}
			let span = limit.checked_sub(start)?;
			// ceiling division of `span / delta`
			let count =
				(span / delta + i64::from(span % delta != 0 && (span < 0) == (delta < 0))).max(0);
			if count > MAX_READ_VALUES as i64 {
				return None;
			}
			let items = (0..count)
				.map(|i| {
					let value = start.checked_add(i.checked_mul(delta)?)?;
					Some(match float {
						true => Item::Float(value as f64),
						false => Item::Int(Int::Concrete(value)),
					})
				})
				.collect::<Option<_>>()?;
			Folded::vector(items)
		}
		"ConstantOfShape" => {
			let dims = concrete_ints(inputs.value(0))?;
			let dims: Vec<usize> =
				dims.iter().map(|&d| usize::try_from(d).ok()).collect::<Option<_>>()?;
			let count = element_count(&dims.iter().map(|&d| d as i64).collect::<Vec<_>>())?;
			if count > MAX_READ_VALUES {
				return None;
			}
			let fill = match attribute("value") {
				Some(Attr::Tensor(data)) => Folded::from_data(&data)?.single()?.clone(),
				None => Item::Float(0.0),
				Some(_) => return None,
			};
			Folded { dims, items: vec![fill; count] }
		}
		_ => return None,
	};
	Some(folded)
}

fn constant(attribute: &dyn Fn(&str) -> Option<Attr>) -> Option<Folded> {
	if let Some(Attr::Tensor(data)) = attribute("value") {
		return Folded::from_data(&data);
	}
	if let Some(Attr::Int(v)) = attribute("value_int") {
		return Some(Folded::scalar(Item::Int(Int::Concrete(v))));
	}
	if let Some(Attr::Float(v)) = attribute("value_float") {
		return Some(Folded::scalar(Item::Float(v)));
	}
	if let Some(Attr::Ints(v)) = attribute("value_ints") {
		return Some(Folded::vector(v.into_iter().map(|v| Item::Int(Int::Concrete(v))).collect()));
	}
	if let Some(Attr::Floats(v)) = attribute("value_floats") {
		return Some(Folded::vector(v.into_iter().map(Item::Float).collect()));
	}
	None
}

fn slice(items: &[Item], start: i64, end: i64, step: i64) -> Option<Vec<Item>> {
	let length = i64::try_from(items.len()).ok()?;
	if step == 0 {
		return None;
	}
	// ONNX `Slice`: negative bounds count from the end, then bounds are clamped
	let resolve = |bound: i64| if bound < 0 { bound.saturating_add(length) } else { bound };
	let (mut index, end) = if step > 0 {
		(resolve(start).clamp(0, length), resolve(end).clamp(0, length))
	} else {
		(resolve(start).clamp(-1, length - 1), resolve(end).clamp(-1, length - 1))
	};
	let mut result = Vec::new();
	while (step > 0 && index < end) || (step < 0 && index > end) {
		result.push(items.get(usize::try_from(index).ok()?)?.clone());
		index = index.checked_add(step)?;
	}
	Some(result)
}

fn cast(data: &Folded, target: i64) -> Option<Folded> {
	use crate::onnx::DataType;
	let target = DataType(i32::try_from(target).ok()?);
	let items = data
		.items
		.iter()
		.map(|item| match target {
			DataType::FLOAT | DataType::DOUBLE | DataType::FLOAT16 | DataType::BFLOAT16 => {
				item_float_value(item).and_then(float_item)
			}
			DataType::BOOL => item_float(item).map(|v| Item::Bool(v != 0.0)),
			_ => match item {
				Item::Int(int) => Some(Item::Int(int.clone())),
				Item::Float(float) if float.is_finite() && float.abs() < 9.0e15 => {
					Some(Item::Int(Int::Concrete(float.trunc() as i64)))
				}
				Item::Bool(flag) => Some(Item::Int(Int::Concrete(i64::from(*flag)))),
				Item::Float(_) | Item::SymbolicFloat(_) => None,
			},
		})
		.collect::<Option<_>>()?;
	Some(Folded { dims: data.dims.clone(), items })
}

/// NumPy broadcasting of two folded tensors of rank 0 or 1.
fn binary(op_type: &str, a: &Folded, b: &Folded, fmod: i64) -> Option<Folded> {
	if a.rank() > 1 || b.rank() > 1 {
		return None;
	}
	let (len_a, len_b) = (a.items.len(), b.items.len());
	let length = match (len_a, len_b) {
		(x, y) if x == y => x,
		(1, y) => y,
		(x, 1) => x,
		_ => return None,
	};
	let dims = if a.rank() == 0 && b.rank() == 0 { Vec::new() } else { vec![length] };
	let mut items = Vec::with_capacity(length);
	for i in 0..length {
		let x = a.items.get(if len_a == 1 { 0 } else { i })?;
		let y = b.items.get(if len_b == 1 { 0 } else { i })?;
		items.push(apply(op_type, x, y, fmod)?);
	}
	Some(Folded { dims, items })
}

fn apply(op_type: &str, x: &Item, y: &Item, fmod: i64) -> Option<Item> {
	if let (Item::Int(a), Item::Int(b)) = (x, y) {
		let result = match op_type {
			"Add" => a.add(b),
			"Sub" => a.sub(b),
			"Mul" => a.mul(b),
			"Div" => match (a.concrete(), b.concrete()) {
				// ONNX integer division truncates
				(Some(a), Some(b)) => a
					.checked_div(b)
					.map(Int::Concrete)
					.ok_or(sinnd::statics::ArithError::DivisionByZero),
				// exporters divide symbolic dims only where it is exact or by a floor (interop §3.3)
				_ => floored_quotient(a, b)
					.map_or_else(|| a.exact_div(b).or_else(|_| a.floor_div(b)), Ok),
			},
			"Mod" if fmod == 0 => a.rem(b),
			"Max" => a.max(b),
			"Min" => a.min(b),
			_ => return None,
		};
		return result.ok().filter(|int| !int.is_unknown()).map(Item::Int);
	}
	if matches!(x, Item::SymbolicFloat(_)) || matches!(y, Item::SymbolicFloat(_)) {
		// spec §7.4: float arithmetic of symbolic dims stays symbolic
		let (a, b) = (item_float_value(x)?, item_float_value(y)?);
		let result = match op_type {
			"Add" => FloatValue::binary(BinaryOp::Add, &a, &b).ok()?,
			"Sub" => FloatValue::binary(BinaryOp::Sub, &a, &b).ok()?,
			"Mul" => FloatValue::binary(BinaryOp::Mul, &a, &b).ok()?,
			"Div" => FloatValue::binary(BinaryOp::Div, &a, &b).ok()?,
			"Pow" => FloatValue::binary(BinaryOp::Pow, &a, &b).ok()?,
			"Max" => FloatValue::call(MathFunction::Max, &[a, b])?.ok()?,
			"Min" => FloatValue::call(MathFunction::Min, &[a, b])?.ok()?,
			_ => return None,
		};
		return float_item(result);
	}
	let (a, b) = (item_float(x)?, item_float(y)?);
	Some(Item::Float(match op_type {
		"Add" => a + b,
		"Sub" => a - b,
		"Mul" => a * b,
		"Div" => a / b,
		"Max" => a.max(b),
		"Min" => a.min(b),
		_ => return None,
	}))
}

#[cfg(test)]
mod tests {
	use super::*;

	fn ints(values: &[i64]) -> Folded {
		Folded::vector(values.iter().map(|&v| Item::Int(Int::Concrete(v))).collect())
	}

	/// interop §3.3: the run-time dims of an export fold back to symbolic dims
	#[test]
	fn folds_shape_computations_3_3() {
		let shape = ShapeValue::Ranked(vec![Int::symbol("N"), Int::symbol("T")]);
		let none = |_: &str| None;
		let inputs = FoldInputs { values: vec![None], shapes: vec![Some(&shape)] };
		let dims = fold("Shape", &inputs, &none).expect("the shape");
		let index = Folded::scalar(Item::Int(Int::Concrete(1)));
		let inputs = FoldInputs { values: vec![Some(&dims), Some(&index)], shapes: vec![] };
		let t = fold("Gather", &inputs, &none).expect("T");
		assert_eq!(t.to_value(), Some(Value::Int(Int::symbol("T"))));
		let t = fold("Unsqueeze", &FoldInputs { values: vec![Some(&t)], shapes: vec![] }, &none)
			.expect("[T]");
		let rest = ints(&[12, -1]);
		let inputs = FoldInputs { values: vec![Some(&t), Some(&rest)], shapes: vec![] };
		let target = fold("Concat", &inputs, &none).expect("the target");
		assert_eq!(target.to_value().expect("a value").to_string(), "(T, 12, -1)");
		let half = fold(
			"Div",
			&FoldInputs {
				values: vec![Some(&t), Some(&Folded::scalar(Item::Int(Int::Concrete(2))))],
				shapes: vec![],
			},
			&none,
		)
		.expect("T / 2");
		assert_eq!(
			half.items,
			vec![Item::Int(Int::symbol("T").exact_div(&2.into()).expect("T/2"))]
		);
	}

	/// interop §3.3: `(a - a % b) / b` is `a ÷ b`, and `-(-a ÷ b)` is `cdiv(a, b)`
	#[test]
	fn folds_floored_divisions_3_3() {
		let (dim, two) = (Int::symbol("T").add(&1.into()).expect("T + 1"), Int::Concrete(2));
		let floored = |a: &Int| {
			let divisible = a.sub(&a.rem(&two).expect("a % 2")).expect("a - a % 2");
			let divided = apply("Div", &Item::Int(divisible), &Item::Int(two.clone()), 0);
			divided.as_ref().and_then(item_int).expect("a ÷ 2")
		};
		assert_eq!(floored(&dim), dim.floor_div(&two).expect("(T + 1) ÷ 2"));
		let quotient = floored(&dim.neg().expect("-T - 1"));
		assert_eq!(negated(&quotient), Some(dim.ceil_div(&two).expect("cdiv(T + 1, 2)")));
		assert_eq!(floored_quotient(&dim, &two), None);
	}

	#[test]
	fn slices_like_onnx() {
		let items = ints(&[1, 2, 3, 4]).items;
		assert_eq!(slice(&items, 1, i64::MAX, 1).map(|v| v.len()), Some(3));
		assert_eq!(slice(&items, -1, -5, -1).map(|v| v.len()), Some(4));
		assert_eq!(slice(&items, 0, 4, 0), None);
	}
}
