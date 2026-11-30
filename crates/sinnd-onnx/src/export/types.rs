//! Element types of ONNX operators for the dtype policy (interop §2.3): which inputs must agree,
//! which inputs have a fixed type, and the type of the outputs. ONNX defines these per operator,
//! so they are a table here; ops of other domains keep the type of their first input.

use super::weights::{is_float, is_integer};
use crate::onnx::DataType;

/// How an operator types its inputs and outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
	/// Numeric inputs of one type; the output has it.
	Numeric,
	/// Float inputs of one type; the output has it.
	Float,
	/// Inputs of one type; the output is `bool`.
	Compare,
	/// `bool` inputs and output.
	Logical,
	/// The data input 0 decides the output type; other inputs are indices or options.
	Data,
	/// Every input has the same type, which the output keeps (`Concat`).
	AllData,
	/// `bool` condition, then two inputs of one type, which the output keeps.
	Where,
	/// The output is `int64` (`ArgMax`, `Shape`).
	Index,
	/// Numeric input 0 reduced; `bool` is reduced as an integer and cast back (interop §2.3).
	Reduce,
	/// The output type comes from the `value` attribute.
	Constant,
}

/// The rule of an operator of the default domain.
pub(super) fn rule(op_type: &str) -> Rule {
	match op_type {
		"Add" | "Sub" | "Mul" | "Div" | "Pow" | "Neg" | "Abs" | "Min" | "Max" | "MatMul"
		| "Mod" | "Range" | "Relu" => Rule::Numeric,
		"Equal" | "Less" | "LessOrEqual" | "Greater" | "GreaterOrEqual" => Rule::Compare,
		"And" | "Or" | "Not" | "Xor" => Rule::Logical,
		"Identity" | "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze" | "Expand" | "Flatten"
		| "Slice" | "Gather" | "Trilu" | "Pad" | "Split" | "Tile" | "Dropout" => Rule::Data,
		"Concat" => Rule::AllData,
		"Where" => Rule::Where,
		"ArgMax" | "ArgMin" | "Shape" => Rule::Index,
		"ReduceSum" | "ReduceMean" | "ReduceMax" | "ReduceMin" => Rule::Reduce,
		"Constant" | "ConstantOfShape" => Rule::Constant,
		_ => Rule::Float,
	}
}

/// Inputs with a fixed element type, whatever the data type.
pub(super) fn fixed_input(op_type: &str, index: usize) -> Option<DataType> {
	let int64 = Some(DataType::INT64);
	match (op_type, index) {
		("Reshape" | "Expand" | "Squeeze" | "Unsqueeze" | "Split" | "Tile" | "Trilu", 1) => int64,
		("ReduceSum" | "ReduceMean" | "ReduceMax" | "ReduceMin", 1) => int64,
		("Gather", 1) | ("ConstantOfShape", 0) | ("Pad", 1) | ("Resize", 3) => int64,
		("Slice", 1..=4) | ("Loop", 0) => int64,
		("Resize", 1 | 2) => Some(DataType::FLOAT),
		("Where", 0) | ("If", 0) | ("Loop", 1) | ("Dropout", 2) => Some(DataType::BOOL),
		_ => None,
	}
}

/// The inputs whose types must agree, by index, among `count` inputs.
pub(super) fn agreeing(op_type: &str, rule: Rule, count: usize) -> Vec<usize> {
	match rule {
		Rule::Data | Rule::Reduce | Rule::Index => vec![0],
		Rule::Where => (1..count).collect(),
		Rule::Constant => Vec::new(),
		// the exponent of `Pow` may have another type
		_ if op_type == "Pow" => vec![0],
		_ => (0..count).filter(|&index| fixed_input(op_type, index).is_none()).collect(),
	}
}

/// The type that inputs of the types `types` agree on under `rule`: the first float type, else
/// the first integer type, else `bool` where the rule allows it, else the real type.
pub(super) fn join(rule: Rule, types: &[DataType], real: DataType) -> DataType {
	let float = types.iter().copied().find(|&dtype| is_float(dtype));
	let integer = types.iter().copied().find(|&dtype| is_integer(dtype));
	match rule {
		Rule::Logical => DataType::BOOL,
		Rule::Float => float.unwrap_or(real),
		Rule::Numeric | Rule::Reduce => float.or(integer).unwrap_or(real),
		_ => float
			.or(integer)
			.or_else(|| types.iter().copied().find(|&dtype| dtype == DataType::BOOL))
			.unwrap_or(real),
	}
}

/// The output type of an operator whose agreeing inputs have the type `joined`.
pub(super) fn output(rule: Rule, joined: DataType) -> DataType {
	match rule {
		Rule::Compare | Rule::Logical => DataType::BOOL,
		Rule::Index => DataType::INT64,
		_ => joined,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// interop §2.3: op outputs follow the ONNX type rules
	#[test]
	fn types_follow_the_onnx_rules_2_3() {
		let real = DataType::FLOAT;
		assert_eq!(output(rule("Equal"), DataType::INT64), DataType::BOOL);
		assert_eq!(output(rule("ArgMax"), DataType::FLOAT), DataType::INT64);
		assert_eq!(output(rule("Add"), DataType::INT64), DataType::INT64);
		let mixed = [DataType::INT64, DataType::FLOAT16];
		assert_eq!(join(rule("Add"), &mixed, real), DataType::FLOAT16);
		assert_eq!(join(rule("Exp"), &[DataType::INT64], real), DataType::FLOAT);
		assert_eq!(join(rule("And"), &[DataType::FLOAT], real), DataType::BOOL);
		assert_eq!(join(rule("Where"), &[DataType::BOOL], real), DataType::BOOL);
		assert_eq!(agreeing("Reshape", rule("Reshape"), 2), [0]);
		assert_eq!(agreeing("Where", rule("Where"), 3), [1, 2]);
		assert_eq!(agreeing("Conv", rule("Conv"), 3), [0, 1, 2]);
		assert_eq!(fixed_input("Slice", 2), Some(DataType::INT64));
	}
}
