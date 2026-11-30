//! Shapes in ONNX (interop §3.3): `TensorShapeProto`s of SiNND shapes, and symbolic dims needed as
//! values (spec §7.4), which become run-time computations: `Shape` of the tensor that has the
//! symbol as a dim, `Gather` of its axis, and `Add`/`Mul`/`Div`/`Mod`/... over `int64` tensors of
//! shape `[1]`, joined with `Concat` where a shape tensor is needed.
//!
//! The normal form of a symbolic dim is a polynomial with rational coefficients (spec §7.4); it is
//! computed as an integer polynomial divided by the common denominator, which divides exactly by
//! contract. `÷` is floored division, `cdiv` its ceiling and `%` the floored remainder, so they are
//! computed with ONNX `Mod` (sign of the divisor) instead of the truncating `Div` alone.

use super::emit::Emitted;
use super::{DimNames, DimSource, Exporter, Lower};
use crate::onnx::{AttributeProto, DataType, Dimension, TensorShapeProto};
use sinnd::diag::Code;
use sinnd::source::Span;
use sinnd::statics::symbolic::{Atom, Poly};
use sinnd::statics::{Int, ShapeValue};

/// The value of `INT64_MAX` that ONNX `Slice` takes for "to the end" (interop §4.1).
pub(super) const TO_END: i64 = i64::MAX;

fn one() -> ShapeValue {
	ShapeValue::Ranked(vec![Int::Concrete(1)])
}

impl Exporter<'_> {
	/// The `TensorShapeProto` of a shape; `None` for an unknown rank (interop §3.3).
	pub fn shape_proto(&self, shape: &ShapeValue) -> Option<TensorShapeProto> {
		let dims = shape.dims()?;
		let dims = dims
			.iter()
			.map(|dim| match dim {
				Int::Concrete(value) => Dimension::value(*value),
				Int::Symbolic(poly) => match poly.as_atom() {
					Some(Atom::Symbol(name)) => Dimension::param(name),
					_ => match self.options.dim_names {
						DimNames::Unnamed => Dimension::unknown(),
						DimNames::Generated => Dimension::param(&generated_name(&dim.to_string())),
					},
				},
				Int::Unknown => Dimension::unknown(),
			})
			.collect();
		Some(TensorShapeProto::new(dims))
	}

	/// Records the axes of a tensor whose dims are single shape symbols as their run-time sources.
	pub fn add_dim_sources(&mut self, tensor: &Emitted) {
		let axes: Vec<(i64, &Int)> = match &tensor.shape {
			ShapeValue::Ranked(dims) => {
				dims.iter().enumerate().map(|(i, d)| (i as i64, d)).collect()
			}
			ShapeValue::Unranked { head, tail } => {
				let length = tail.len() as i64;
				let head = head.iter().enumerate().map(|(i, d)| (i as i64, d));
				let tail = tail.iter().enumerate().map(|(i, d)| (i as i64 - length, d));
				head.chain(tail).collect()
			}
		};
		for (axis, dim) in axes {
			if let Int::Symbolic(poly) = dim
				&& let Some(Atom::Symbol(name)) = poly.as_atom()
				&& !self.dim_sources.contains_key(name)
			{
				let source = DimSource { tensor: tensor.clone(), axis };
				self.dim_sources.insert(name.clone(), source);
			}
		}
	}

	/// `Shape(tensor)`, once per body.
	pub fn shape_of(&mut self, tensor: &Emitted) -> Emitted {
		let key = format!("shape:{}", tensor.name);
		if let Some(shape) = self.cached_dim(&key) {
			return shape;
		}
		let base = format!("{}~shape", tensor.name);
		let rank =
			tensor.shape.dims().map_or(Int::Unknown, |dims| Int::Concrete(dims.len() as i64));
		let shape = ShapeValue::Ranked(vec![rank]);
		let inputs = vec![tensor.name.clone()];
		let shape = self.helper("Shape", &base, inputs, Vec::new(), DataType::INT64, shape);
		self.cache_dim(key, &shape);
		shape
	}

	/// A dim as an `int64` tensor of shape `[1]`.
	pub fn dim_vector(&mut self, dim: &Int, span: Span) -> Lower<Emitted> {
		match dim {
			Int::Concrete(value) => Ok(self.int64_vector(&[*value])),
			Int::Symbolic(poly) => self.poly(poly, span),
			Int::Unknown => Err(self.error(
				Code::NoDimSource,
				span,
				"an unknown dim `_` is needed at run time, but cannot be computed",
			)),
		}
	}

	/// A dim as an `int64` scalar.
	pub fn dim_scalar(&mut self, dim: &Int, span: Span) -> Lower<Emitted> {
		if let Int::Concrete(value) = dim {
			return Ok(self.int64_scalar(*value));
		}
		let vector = self.dim_vector(dim, span)?;
		let axes = self.int64_vector(&[0]);
		let base = format!("{}~scalar", vector.name);
		let shape = ShapeValue::Ranked(Vec::new());
		Ok(self.helper(
			"Squeeze",
			&base,
			vec![vector.name, axes.name],
			Vec::new(),
			DataType::INT64,
			shape,
		))
	}

	/// Dims as a rank-1 `int64` tensor; `unknown` is written for `_` dims if given (`-1` in a
	/// `Reshape` shape, interop §2.2), else they are errors.
	pub fn dims_tensor(
		&mut self,
		dims: &[Int],
		unknown: Option<i64>,
		span: Span,
	) -> Lower<Emitted> {
		let key = format!("dims:{dims:?}:{unknown:?}");
		if let Some(found) = self.cached_dim(&key) {
			return Ok(found);
		}
		let value = self.dims_uncached(dims, unknown, span)?;
		self.cache_dim(key, &value);
		Ok(value)
	}

	fn dims_uncached(&mut self, dims: &[Int], unknown: Option<i64>, span: Span) -> Lower<Emitted> {
		let mut parts: Vec<Emitted> = Vec::new();
		let mut run: Vec<i64> = Vec::new();
		for dim in dims {
			match (dim, unknown) {
				(Int::Concrete(value), _) => run.push(*value),
				(Int::Unknown, Some(value)) => run.push(value),
				_ => {
					if !run.is_empty() {
						parts.push(self.int64_vector(&std::mem::take(&mut run)));
					}
					parts.push(self.dim_vector(dim, span)?);
				}
			}
		}
		if !run.is_empty() || parts.is_empty() {
			parts.push(self.int64_vector(&run));
		}
		if let [single] = parts.as_slice() {
			return Ok(single.clone());
		}
		let shape = ShapeValue::Ranked(vec![Int::Concrete(dims.len() as i64)]);
		let inputs = parts.into_iter().map(|part| part.name).collect();
		let attrs = vec![AttributeProto::int("axis", 0)];
		Ok(self.helper("Concat", "~dims", inputs, attrs, DataType::INT64, shape))
	}

	fn binary(&mut self, op_type: &str, a: &Emitted, b: &Emitted) -> Emitted {
		let base = format!("~dim_{}", op_type.to_ascii_lowercase());
		self.helper(
			op_type,
			&base,
			vec![a.name.clone(), b.name.clone()],
			Vec::new(),
			DataType::INT64,
			one(),
		)
	}

	fn unary(&mut self, op_type: &str, a: &Emitted) -> Emitted {
		let base = format!("~dim_{}", op_type.to_ascii_lowercase());
		self.helper(op_type, &base, vec![a.name.clone()], Vec::new(), DataType::INT64, one())
	}

	/// A symbolic normal form as an `int64` tensor of shape `[1]`.
	fn poly(&mut self, poly: &Poly, span: Span) -> Lower<Emitted> {
		let key = format!("dim:{poly:?}");
		if let Some(found) = self.cached_dim(&key) {
			return Ok(found);
		}
		let too_large = |exporter: &mut Self| {
			exporter.error(Code::IntegerOverflow, span, "a symbolic dim overflows a 64-bit integer")
		};
		let mut denominator: i128 = 1;
		for (_, coefficient) in poly.terms() {
			let d = coefficient.denominator();
			let lcm = (denominator / gcd(denominator, d)).checked_mul(d);
			match lcm {
				Some(lcm) if lcm <= i128::from(i64::MAX) => denominator = lcm,
				_ => return Err(too_large(self)),
			}
		}
		let mut sum: Option<Emitted> = None;
		for (monomial, coefficient) in poly.terms() {
			let scaled =
				coefficient.numerator().checked_mul(denominator / coefficient.denominator());
			let Some(scaled) = scaled.and_then(|scaled| i64::try_from(scaled).ok()) else {
				return Err(too_large(self));
			};
			let mut product: Option<Emitted> = None;
			for (atom, exponent) in monomial.factors() {
				let value = self.atom(atom, span)?;
				for _ in 0..*exponent {
					product = Some(match product {
						Some(product) => self.binary("Mul", &product, &value),
						None => value.clone(),
					});
				}
			}
			let term = match product {
				None => self.int64_vector(&[scaled]),
				Some(product) if scaled == 1 => product,
				Some(product) => {
					let factor = self.int64_vector(&[scaled]);
					self.binary("Mul", &factor, &product)
				}
			};
			sum = Some(match sum {
				Some(sum) => self.binary("Add", &sum, &term),
				None => term,
			});
		}
		let mut value = match sum {
			Some(sum) => sum,
			None => self.int64_vector(&[0]),
		};
		if denominator != 1 {
			let Ok(divisor) = i64::try_from(denominator) else { return Err(too_large(self)) };
			let divisor = self.int64_vector(&[divisor]);
			value = self.binary("Div", &value, &divisor);
		}
		self.cache_dim(key, &value);
		Ok(value)
	}

	fn atom(&mut self, atom: &Atom, span: Span) -> Lower<Emitted> {
		Ok(match atom {
			Atom::Symbol(name) => self.symbol(name, span)?,
			Atom::ExactDiv(a, b) => {
				let (a, b) = (self.poly(a, span)?, self.poly(b, span)?);
				self.binary("Div", &a, &b)
			}
			Atom::FloorDiv(a, b) => {
				let (a, b) = (self.poly(a, span)?, self.poly(b, span)?);
				self.floor_div(&a, &b)
			}
			Atom::CeilDiv(a, b) => {
				let (a, b) = (self.poly(a, span)?, self.poly(b, span)?);
				let negated = self.unary("Neg", &a);
				let floor = self.floor_div(&negated, &b);
				self.unary("Neg", &floor)
			}
			Atom::Rem(a, b) => {
				let (a, b) = (self.poly(a, span)?, self.poly(b, span)?);
				self.binary("Mod", &a, &b)
			}
			Atom::Min(a, b) => {
				let (a, b) = (self.poly(a, span)?, self.poly(b, span)?);
				self.binary("Min", &a, &b)
			}
			Atom::Max(a, b) => {
				let (a, b) = (self.poly(a, span)?, self.poly(b, span)?);
				self.binary("Max", &a, &b)
			}
			Atom::Abs(a) => {
				let a = self.poly(a, span)?;
				self.unary("Abs", &a)
			}
			Atom::Pow(a, b) => {
				let (a, b) = (self.poly(a, span)?, self.poly(b, span)?);
				self.binary("Pow", &a, &b)
			}
		})
	}

	/// `a ÷ b` floored: `(a - a % b) / b`, with the remainder of the sign of `b`.
	fn floor_div(&mut self, a: &Emitted, b: &Emitted) -> Emitted {
		let remainder = self.binary("Mod", a, b);
		let difference = self.binary("Sub", a, &remainder);
		self.binary("Div", &difference, b)
	}

	/// The run-time value of a shape symbol: `Gather(Shape(x), [axis])`.
	fn symbol(&mut self, name: &str, span: Span) -> Lower<Emitted> {
		let key = format!("symbol:{name}");
		if let Some(found) = self.cached_dim(&key) {
			return Ok(found);
		}
		let Some(source) = self.dim_sources.get(name).cloned() else {
			return Err(self.report(
				sinnd::diag::Diagnostic::new(
					Code::NoDimSource,
					span,
					format!(
						"the symbolic dim `{name}` is needed at run time, but no input has it as a dim"
					),
				)
				.with_help(format!(
					"give `{name}` a value with `-D` or bind it to a dim of a model input"
				)),
			));
		};
		let shape = self.shape_of(&source.tensor);
		let axis = self.int64_vector(&[source.axis]);
		let base = format!("~{}", generated_name(name));
		let inputs = vec![shape.name, axis.name];
		let value = self.helper("Gather", &base, inputs, Vec::new(), DataType::INT64, one());
		self.cache_dim(key, &value);
		Ok(value)
	}

	pub fn cached_dim(&self, key: &str) -> Option<Emitted> {
		self.bodies.iter().rev().find_map(|body| body.cache.get(key).cloned())
	}

	pub fn cache_dim(&mut self, key: String, value: &Emitted) {
		if let Some(body) = self.bodies.last_mut() {
			body.cache.insert(key, value.clone());
		}
	}
}

fn gcd(a: i128, b: i128) -> i128 {
	let (mut a, mut b) = (a.abs(), b.abs());
	while b != 0 {
		(a, b) = (b, a % b);
	}
	a.max(1)
}

/// A `dim_param` for a dim expression (interop §3.3, `--dim-names generated`): operators become
/// words (`H / 2` is `H_div_2`), a name that would start with a digit gets the prefix `dim_`.
pub(super) fn generated_name(expression: &str) -> String {
	let mut name = String::new();
	let mut previous: Option<char> = None;
	for c in expression.chars() {
		let word = match c {
			'+' => Some("_plus_"),
			'-' => Some("_minus_"),
			'*' => Some("_mul_"),
			'/' => Some("_div_"),
			'÷' => Some("_floordiv_"),
			'%' => Some("_mod_"),
			'^' => Some("_pow_"),
			' ' => Some(""),
			_ if c.is_alphanumeric() || c == '_' => None,
			_ => Some("_"),
		};
		match word {
			Some(word) => name.push_str(word),
			None => {
				// numeric juxtaposition `2C` is a product
				if c.is_alphabetic() && previous.is_some_and(|p| p.is_ascii_digit()) {
					name.push_str("_mul_");
				}
				name.push(c);
			}
		}
		if c != ' ' {
			previous = Some(c);
		}
	}
	let mut collapsed = String::with_capacity(name.len());
	for c in name.chars() {
		if !(c == '_' && collapsed.ends_with('_')) {
			collapsed.push(c);
		}
	}
	let trimmed = collapsed.trim_matches('_');
	match trimmed.chars().next() {
		Some(first) if first.is_alphabetic() => trimmed.to_owned(),
		_ => format!("dim_{trimmed}"),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// interop §3.3: generated `dim_param`s are identifiers
	#[test]
	fn generates_identifiers_for_dim_expressions_3_3() {
		assert_eq!(generated_name("H / 2"), "H_div_2");
		assert_eq!(generated_name("2C"), "dim_2_mul_C");
		assert_eq!(generated_name("N + 1"), "N_plus_1");
		assert_eq!(generated_name("cdiv(L, 2)"), "cdiv_L_2");
		assert_eq!(generated_name("(H - 1) ÷ 2"), "H_minus_1_floordiv_2");
	}
}
