//! Static types (spec §5.2): the hyper-parameter types as declared ([`TypeSpec`]) and the types the
//! checker infers for static expressions ([`Ty`]). [`fits`] decides whether a value of an inferred
//! type is accepted where a declared type is expected, with the only two implicit conversions
//! int-to-float and scalar-to-tuple.

use crate::ast::{Expr, ExprKind, Type, TypeKind, UnaryOp};
use std::fmt;

/// A declared hyper-parameter type.
#[derive(Debug, Clone, PartialEq)]
pub enum TypeSpec {
	Int,
	Float,
	Bool,
	String,
	Shape,
	Layer,
	Array,
	/// `enum(:a, :b)`: the symbol names without `:`.
	Enum(Vec<String>),
	/// `(T1, T2)`
	Tuple(Vec<TypeSpec>),
	/// `(T...)`
	Variadic(Box<TypeSpec>),
	/// `T1 | T2`
	Union(Vec<TypeSpec>),
	/// No declared type and no literal default to infer it from: any value is accepted.
	Any,
}

impl TypeSpec {
	/// Converts a type of the AST; grouping parentheses disappear.
	///
	/// @param[in] ty - declared type
	pub fn from_ast(ty: &Type) -> TypeSpec {
		match &ty.kind {
			TypeKind::Int => TypeSpec::Int,
			TypeKind::Float => TypeSpec::Float,
			TypeKind::Bool => TypeSpec::Bool,
			TypeKind::String => TypeSpec::String,
			TypeKind::Shape => TypeSpec::Shape,
			TypeKind::Layer => TypeSpec::Layer,
			TypeKind::Array => TypeSpec::Array,
			TypeKind::Enum(symbols) => {
				TypeSpec::Enum(symbols.iter().map(|symbol| symbol.name.clone()).collect())
			}
			TypeKind::Tuple(items) => {
				TypeSpec::Tuple(items.iter().map(TypeSpec::from_ast).collect())
			}
			TypeKind::Variadic(item) => TypeSpec::Variadic(Box::new(TypeSpec::from_ast(item))),
			TypeKind::Union(members) => {
				TypeSpec::Union(members.iter().map(TypeSpec::from_ast).collect())
			}
			TypeKind::Paren(inner) => TypeSpec::from_ast(inner),
		}
	}

	/// Infers the type of an untyped hyper-parameter `name = default` from a literal default;
	/// other defaults give [`TypeSpec::Any`].
	///
	/// @param[in] default - default value
	pub fn from_literal(default: &Expr) -> TypeSpec {
		match &default.kind {
			ExprKind::Int(_) => TypeSpec::Int,
			ExprKind::Float(_) => TypeSpec::Float,
			ExprKind::Bool(_) => TypeSpec::Bool,
			ExprKind::Str(_) => TypeSpec::String,
			ExprKind::Shape(_) => TypeSpec::Shape,
			ExprKind::Paren(inner) => TypeSpec::from_literal(inner),
			ExprKind::Unary { op: UnaryOp::Neg | UnaryOp::Plus, operand } => {
				match TypeSpec::from_literal(operand) {
					spec @ (TypeSpec::Int | TypeSpec::Float) => spec,
					_ => TypeSpec::Any,
				}
			}
			ExprKind::Tuple(items) if !items.is_empty() => {
				let items: Vec<_> = items.iter().map(TypeSpec::from_literal).collect();
				if items.contains(&TypeSpec::Any) { TypeSpec::Any } else { TypeSpec::Tuple(items) }
			}
			_ => TypeSpec::Any,
		}
	}

	/// Returns the static type of a value of this type inside the body.
	pub fn value_type(&self) -> Ty {
		match self {
			TypeSpec::Int => Ty::Int,
			TypeSpec::Float => Ty::Float,
			TypeSpec::Bool => Ty::Bool,
			TypeSpec::String => Ty::String,
			TypeSpec::Shape => Ty::Shape,
			TypeSpec::Array => Ty::Array,
			TypeSpec::Enum(symbols) => match symbols.as_slice() {
				[single] => Ty::Symbol(Some(single.clone())),
				_ => Ty::Symbol(None),
			},
			TypeSpec::Tuple(items) => Ty::Tuple(items.iter().map(TypeSpec::value_type).collect()),
			TypeSpec::Variadic(item) => Ty::List(Box::new(item.value_type())),
			TypeSpec::Layer | TypeSpec::Union(_) | TypeSpec::Any => Ty::Unknown,
		}
	}

	/// Returns `true` if a layer value is accepted.
	pub fn accepts_layer(&self) -> bool {
		match self {
			TypeSpec::Layer | TypeSpec::Any => true,
			TypeSpec::Union(members) => members.iter().any(TypeSpec::accepts_layer),
			_ => false,
		}
	}

	/// Returns `true` if this is the type `layer` alone.
	pub fn is_layer(&self) -> bool {
		*self == TypeSpec::Layer
	}

	/// Returns `true` if a hyper-parameter of this type can stand for one dimension of an input
	/// shape (spec §7.2).
	pub fn can_be_dim(&self) -> bool {
		match self {
			TypeSpec::Int | TypeSpec::Any => true,
			TypeSpec::Union(members) => members.iter().any(TypeSpec::can_be_dim),
			_ => false,
		}
	}

	/// Returns `true` if a hyper-parameter of this type can be splatted into an input shape
	/// (`[s...]`, spec §7.1).
	pub fn can_be_dims(&self) -> bool {
		match self {
			TypeSpec::Shape | TypeSpec::Any => true,
			TypeSpec::Variadic(item) => **item == TypeSpec::Int,
			TypeSpec::Tuple(items) => items.iter().all(|item| *item == TypeSpec::Int),
			TypeSpec::Union(members) => members.iter().any(TypeSpec::can_be_dims),
			_ => false,
		}
	}
}

impl fmt::Display for TypeSpec {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			TypeSpec::Int => f.write_str("int"),
			TypeSpec::Float => f.write_str("float"),
			TypeSpec::Bool => f.write_str("bool"),
			TypeSpec::String => f.write_str("string"),
			TypeSpec::Shape => f.write_str("shape"),
			TypeSpec::Layer => f.write_str("layer"),
			TypeSpec::Array => f.write_str("array"),
			TypeSpec::Enum(symbols) => {
				let symbols: Vec<_> = symbols.iter().map(|symbol| format!(":{symbol}")).collect();
				write!(f, "enum({})", symbols.join(", "))
			}
			TypeSpec::Tuple(items) => match items.as_slice() {
				[single] => write!(f, "({single},)"),
				_ => write!(f, "({})", join(items)),
			},
			TypeSpec::Variadic(item) => write!(f, "({item}...)"),
			TypeSpec::Union(members) => {
				let members: Vec<_> = members.iter().map(ToString::to_string).collect();
				f.write_str(&members.join(" | "))
			}
			TypeSpec::Any => f.write_str("any"),
		}
	}
}

/// The inferred type of a static value.
#[derive(Debug, Clone, PartialEq)]
pub enum Ty {
	Int,
	Float,
	Bool,
	String,
	/// A symbol, with its name if known.
	Symbol(Option<String>),
	Nothing,
	Shape,
	/// `start:stop` or `start:step:stop`.
	Range,
	/// A value of an `array` hyper-parameter.
	Array,
	/// A tuple of known length.
	Tuple(Vec<Ty>),
	/// A tuple of unknown length with elements of one type, e.g. the result of `let x = for`.
	List(Box<Ty>),
	/// Not known before elaboration; accepted everywhere.
	Unknown,
}

impl Ty {
	/// Returns `true` for `int` and `float`.
	pub fn is_number(&self) -> bool {
		matches!(self, Ty::Int | Ty::Float)
	}

	/// Returns `true` for the scalar types that can be promoted to a tuple (spec §5.2).
	fn is_scalar(&self) -> bool {
		matches!(self, Ty::Int | Ty::Float | Ty::Bool | Ty::String | Ty::Symbol(_))
	}

	/// Returns `true` if the value can stand for dims in a shape: a shape or a tuple of ints.
	pub fn is_dims(&self) -> bool {
		match self {
			Ty::Shape | Ty::Unknown => true,
			Ty::List(item) => matches!(**item, Ty::Int | Ty::Unknown),
			Ty::Tuple(items) => items.iter().all(|item| matches!(item, Ty::Int | Ty::Unknown)),
			_ => false,
		}
	}

	/// Returns the elements of a tuple, or `None` if this is no tuple of known length.
	pub fn tuple_items(&self) -> Option<&[Ty]> {
		match self {
			Ty::Tuple(items) => Some(items),
			_ => None,
		}
	}
}

impl fmt::Display for Ty {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Ty::Int => f.write_str("int"),
			Ty::Float => f.write_str("float"),
			Ty::Bool => f.write_str("bool"),
			Ty::String => f.write_str("string"),
			Ty::Symbol(Some(name)) => write!(f, ":{name}"),
			Ty::Symbol(None) => f.write_str("symbol"),
			Ty::Nothing => f.write_str("nothing"),
			Ty::Shape => f.write_str("shape"),
			Ty::Range => f.write_str("range"),
			Ty::Array => f.write_str("array"),
			Ty::Tuple(items) => match items.as_slice() {
				[single] => write!(f, "({single},)"),
				_ => write!(f, "({})", join(items)),
			},
			Ty::List(item) => write!(f, "({item}...)"),
			Ty::Unknown => f.write_str("unknown"),
		}
	}
}

fn join<T: fmt::Display>(items: &[T]) -> String {
	items.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
}

/// Whether a value is accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Fit {
	No,
	/// Depends on values only known at elaboration.
	Maybe,
	Yes,
}

impl Fit {
	fn all(fits: impl IntoIterator<Item = Fit>) -> Fit {
		fits.into_iter().min().unwrap_or(Fit::Yes)
	}
}

/// Decides whether a static value of type `ty` is accepted for the declared type `spec`
/// (spec §5.2). `nothing` and layer values are decided by the caller.
///
/// @param[in] spec - declared type
/// @param[in] ty - type of the value
pub fn fits(spec: &TypeSpec, ty: &Ty) -> Fit {
	if *ty == Ty::Unknown {
		return Fit::Maybe;
	}
	match spec {
		TypeSpec::Any => Fit::Yes,
		TypeSpec::Int => yes_if(*ty == Ty::Int),
		// spec §5.2: int-to-float
		TypeSpec::Float => yes_if(ty.is_number()),
		TypeSpec::Bool => yes_if(*ty == Ty::Bool),
		TypeSpec::String => yes_if(*ty == Ty::String),
		TypeSpec::Shape => yes_if(*ty == Ty::Shape),
		TypeSpec::Layer => Fit::No,
		TypeSpec::Array => array_fit(ty),
		TypeSpec::Enum(symbols) => match ty {
			Ty::Symbol(Some(name)) => yes_if(symbols.contains(name)),
			Ty::Symbol(None) => Fit::Maybe,
			_ => Fit::No,
		},
		TypeSpec::Tuple(items) => match ty {
			Ty::Tuple(values) if values.len() == items.len() => {
				Fit::all(items.iter().zip(values).map(|(item, value)| fits(item, value)))
			}
			Ty::List(value) => Fit::all(items.iter().map(|item| fits(item, value))).min(Fit::Maybe),
			// spec §5.2: scalar-to-tuple promotion for homogeneous tuples
			scalar if scalar.is_scalar() && items.windows(2).all(|pair| pair[0] == pair[1]) => {
				items.first().map_or(Fit::No, |item| fits(item, scalar))
			}
			_ => Fit::No,
		},
		TypeSpec::Variadic(item) => match ty {
			Ty::Tuple(values) => Fit::all(values.iter().map(|value| fits(item, value))),
			Ty::List(value) => fits(item, value),
			// spec §5.2: a scalar becomes a one-element tuple
			scalar if scalar.is_scalar() => fits(item, scalar),
			_ => Fit::No,
		},
		TypeSpec::Union(members) => {
			members.iter().map(|member| fits(member, ty)).max().unwrap_or(Fit::No)
		}
	}
}

fn yes_if(condition: bool) -> Fit {
	if condition { Fit::Yes } else { Fit::No }
}

/// Layout of a nested tuple as an `array` value (spec §5.2).
#[derive(Debug, Clone, PartialEq)]
enum Layout {
	/// Dims and whether the elements are `bool`.
	Known(Vec<usize>, bool),
	Unknown,
	Invalid,
}

fn array_fit(ty: &Ty) -> Fit {
	match array_layout(ty) {
		Layout::Known(..) => Fit::Yes,
		Layout::Unknown => Fit::Maybe,
		Layout::Invalid => Fit::No,
	}
}

fn array_layout(ty: &Ty) -> Layout {
	match ty {
		Ty::Int | Ty::Float => Layout::Known(Vec::new(), false),
		Ty::Bool => Layout::Known(Vec::new(), true),
		Ty::Unknown | Ty::Array | Ty::List(_) => Layout::Unknown,
		Ty::Tuple(items) => {
			let mut layout = None;
			for item in items {
				match array_layout(item) {
					Layout::Invalid => return Layout::Invalid,
					Layout::Unknown => return Layout::Unknown,
					known => match &layout {
						None => layout = Some(known),
						// a ragged nesting, or `bool` next to numbers, is an error
						Some(first) if *first != known => return Layout::Invalid,
						Some(_) => {}
					},
				}
			}
			match layout {
				Some(Layout::Known(mut dims, is_bool)) => {
					dims.insert(0, items.len());
					Layout::Known(dims, is_bool)
				}
				_ => Layout::Known(vec![0], false),
			}
		}
		_ => Layout::Invalid,
	}
}

/// Returns the type of a value that is either `a` or `b` (branches, `ifelse`).
///
/// @param[in] a - first type
/// @param[in] b - second type
pub fn join_types(a: &Ty, b: &Ty) -> Ty {
	match (a, b) {
		_ if a == b => a.clone(),
		(Ty::Int, Ty::Float) | (Ty::Float, Ty::Int) => Ty::Float,
		(Ty::Symbol(_), Ty::Symbol(_)) => Ty::Symbol(None),
		(Ty::Tuple(x), Ty::Tuple(y)) if x.len() == y.len() => {
			Ty::Tuple(x.iter().zip(y).map(|(x, y)| join_types(x, y)).collect())
		}
		(Ty::List(x), Ty::List(y)) => Ty::List(Box::new(join_types(x, y))),
		_ => Ty::Unknown,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	fn tuple(items: &[Ty]) -> Ty {
		Ty::Tuple(items.to_vec())
	}

	#[test]
	fn int_to_float_only_5_2() {
		assert_eq!(fits(&TypeSpec::Float, &Ty::Int), Fit::Yes);
		assert_eq!(fits(&TypeSpec::Int, &Ty::Float), Fit::No);
		assert_eq!(fits(&TypeSpec::String, &Ty::Symbol(Some("a".into()))), Fit::No);
	}

	#[test]
	fn scalar_to_tuple_promotion_5_2() {
		let pair = TypeSpec::Tuple(vec![TypeSpec::Int, TypeSpec::Int]);
		assert_eq!(fits(&pair, &Ty::Int), Fit::Yes);
		assert_eq!(fits(&pair, &tuple(&[Ty::Int, Ty::Int])), Fit::Yes);
		assert_eq!(fits(&pair, &tuple(&[Ty::Int])), Fit::No);
		let mixed = TypeSpec::Tuple(vec![TypeSpec::Int, TypeSpec::Float]);
		assert_eq!(fits(&mixed, &Ty::Int), Fit::No);
		let variadic = TypeSpec::Variadic(Box::new(TypeSpec::Int));
		assert_eq!(fits(&variadic, &Ty::Int), Fit::Yes);
		assert_eq!(fits(&variadic, &tuple(&[Ty::Int, Ty::Float])), Fit::No);
		assert_eq!(fits(&variadic, &Ty::List(Box::new(Ty::Int))), Fit::Yes);
	}

	#[test]
	fn enums_unions_and_unknowns() {
		let mode = TypeSpec::Enum(vec!["same".into(), "valid".into()]);
		assert_eq!(fits(&mode, &Ty::Symbol(Some("same".into()))), Fit::Yes);
		assert_eq!(fits(&mode, &Ty::Symbol(Some("full".into()))), Fit::No);
		assert_eq!(fits(&mode, &Ty::Symbol(None)), Fit::Maybe);
		let union = TypeSpec::Union(vec![TypeSpec::Tuple(vec![TypeSpec::Int; 2]), mode]);
		assert_eq!(fits(&union, &Ty::Int), Fit::Yes);
		assert_eq!(fits(&union, &Ty::String), Fit::No);
		assert_eq!(fits(&TypeSpec::Int, &Ty::Unknown), Fit::Maybe);
	}

	#[test]
	fn arrays_are_rectangular_with_one_element_type_5_2() {
		let row = tuple(&[Ty::Int, Ty::Float]);
		assert_eq!(fits(&TypeSpec::Array, &tuple(&[row.clone(), row.clone()])), Fit::Yes);
		assert_eq!(fits(&TypeSpec::Array, &tuple(&[row.clone(), tuple(&[Ty::Int])])), Fit::No);
		assert_eq!(fits(&TypeSpec::Array, &tuple(&[Ty::Bool, Ty::Int])), Fit::No);
		assert_eq!(fits(&TypeSpec::Array, &Ty::Bool), Fit::Yes);
		assert_eq!(fits(&TypeSpec::Array, &Ty::String), Fit::No);
	}

	#[test]
	fn displays_types() {
		let spec = TypeSpec::Union(vec![
			TypeSpec::Tuple(vec![TypeSpec::Int]),
			TypeSpec::Variadic(Box::new(TypeSpec::Float)),
			TypeSpec::Enum(vec!["a".into()]),
		]);
		assert_eq!(spec.to_string(), "(int,) | (float...) | enum(:a)");
		assert_eq!(tuple(&[Ty::Int, Ty::Symbol(Some("x".into()))]).to_string(), "(int, :x)");
	}
}
