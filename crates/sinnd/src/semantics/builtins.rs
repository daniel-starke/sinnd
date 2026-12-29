//! Builtin static functions and constants (spec §6.4), and the op `Rearrange` (spec §7.5), that
//! have no definition in `std.core`. They rank like `std.core` names: local values, own
//! definitions and explicit imports shadow them (spec §4). The math functions that also exist as
//! tensor ops (`abs`, `min`, ...) are `std.core` ops; calls with static arguments compute static
//! values instead (see [`STATIC_MATH`]).

/// A builtin function or constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Builtin {
	Len,
	Size,
	IsNothing,
	IfElse,
	Zip,
	Enumerate,
	Prod,
	Sum,
	Known,
	Fill,
	Broadcast,
	Dims,
	Remove,
	/// `div`, the function form of `÷` (floor division).
	Div,
	/// Ceiling division.
	Cdiv,
	/// Repeats a tuple to a given length: one value per spatial dim of a convolution.
	Spread,
	/// The constant float infinity.
	Inf,
	/// `Rearrange(x, from, to)`: the tensor op of spec §7.5, whose patterns name axes.
	Rearrange,
}

impl Builtin {
	/// All builtins.
	pub const ALL: &'static [Builtin] = &[
		Builtin::Len,
		Builtin::Size,
		Builtin::IsNothing,
		Builtin::IfElse,
		Builtin::Zip,
		Builtin::Enumerate,
		Builtin::Prod,
		Builtin::Sum,
		Builtin::Known,
		Builtin::Fill,
		Builtin::Broadcast,
		Builtin::Dims,
		Builtin::Remove,
		Builtin::Div,
		Builtin::Cdiv,
		Builtin::Spread,
		Builtin::Inf,
		Builtin::Rearrange,
	];

	/// Returns the name of the builtin.
	pub fn name(self) -> &'static str {
		match self {
			Builtin::Len => "len",
			Builtin::Size => "size",
			Builtin::IsNothing => "isnothing",
			Builtin::IfElse => "ifelse",
			Builtin::Zip => "zip",
			Builtin::Enumerate => "enumerate",
			Builtin::Prod => "prod",
			Builtin::Sum => "sum",
			Builtin::Known => "known",
			Builtin::Fill => "fill",
			Builtin::Broadcast => "broadcast",
			Builtin::Dims => "dims",
			Builtin::Remove => "remove",
			Builtin::Div => "div",
			Builtin::Cdiv => "cdiv",
			Builtin::Spread => "spread",
			Builtin::Inf => "inf",
			Builtin::Rearrange => crate::rearrange::NAME,
		}
	}

	/// Returns the builtin called `name`, if any.
	///
	/// @param[in] name - identifier
	pub fn from_name(name: &str) -> Option<Builtin> {
		Builtin::ALL.iter().copied().find(|builtin| builtin.name() == name)
	}

	/// Returns the minimum and maximum argument count of a builtin function, `None` for a
	/// constant.
	pub fn arity(self) -> Option<(usize, usize)> {
		Some(match self {
			Builtin::Len
			| Builtin::IsNothing
			| Builtin::Enumerate
			| Builtin::Prod
			| Builtin::Sum
			| Builtin::Known
			| Builtin::Dims => (1, 1),
			Builtin::Size
			| Builtin::Fill
			| Builtin::Remove
			| Builtin::Div
			| Builtin::Cdiv
			| Builtin::Spread => (2, 2),
			Builtin::IfElse | Builtin::Rearrange => (3, 3),
			Builtin::Zip | Builtin::Broadcast => (1, usize::MAX),
			Builtin::Inf => return None,
		})
	}
}

/// The `std.core` ops that compute a static value when applied to static scalars (spec §6.4),
/// with their argument count.
pub const STATIC_MATH: &[(&str, usize)] = &[
	("abs", 1),
	("sqrt", 1),
	("exp", 1),
	("log", 1),
	("sin", 1),
	("cos", 1),
	("tanh", 1),
	("sigmoid", 1),
	("atan", 1),
	("atan2", 2),
	("floor", 1),
	("ceil", 1),
	("round", 1),
	("sign", 1),
	("min", 2),
	("max", 2),
];

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn names_round_trip() {
		for &builtin in Builtin::ALL {
			assert_eq!(Builtin::from_name(builtin.name()), Some(builtin));
		}
		assert_eq!(Builtin::from_name("min"), None);
	}
}
