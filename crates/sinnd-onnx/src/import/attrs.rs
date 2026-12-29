//! ONNX attribute values in a form the importer compares and solves with, and the defaults ONNX
//! gives absent attributes of the operators the standard library maps (ONNX operator docs,
//! opset 23). Element types are not compared: SiNND tensors have none (spec §1.2), so a tensor
//! attribute compares by its dims and numbers only.

use super::tensor::{Elements, TensorData, read, widen};
use crate::onnx::{AttributeProto, AttributeType};
use sinnd::solve::same_float;
use sinnd::statics::{FloatValue, Int, Value};

/// An attribute value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Attr {
	Int(i64),
	Float(f64),
	Str(String),
	Ints(Vec<i64>),
	Floats(Vec<f64>),
	Strings(Vec<String>),
	Tensor(TensorData),
	/// A subgraph, sparse tensor, type or reference: never equal to anything.
	Other,
}

fn text(bytes: &[u8]) -> String {
	String::from_utf8_lossy(bytes).into_owned()
}

/// The kind of an attribute: its `type`, else the first value field set (old writers).
pub(crate) fn kind(attribute: &AttributeProto) -> AttributeType {
	if attribute.r#type != AttributeType::UNDEFINED {
		return attribute.r#type;
	}
	if attribute.t.is_some() {
		AttributeType::TENSOR
	} else if attribute.g.is_some() {
		AttributeType::GRAPH
	} else if !attribute.floats.is_empty() {
		AttributeType::FLOATS
	} else if !attribute.ints.is_empty() {
		AttributeType::INTS
	} else if !attribute.strings.is_empty() {
		AttributeType::STRINGS
	} else if !attribute.s.is_empty() {
		AttributeType::STRING
	} else if attribute.f != 0.0 {
		AttributeType::FLOAT
	} else {
		AttributeType::INT
	}
}

impl Attr {
	/// The value of an ONNX attribute; references to function attributes are [`Attr::Other`].
	pub fn of(attribute: &AttributeProto) -> Attr {
		if !attribute.ref_attr_name.is_empty() {
			return Attr::Other;
		}
		match kind(attribute) {
			AttributeType::INT => Attr::Int(attribute.i),
			AttributeType::FLOAT => Attr::Float(widen(attribute.f)),
			AttributeType::STRING => Attr::Str(text(&attribute.s)),
			AttributeType::INTS => Attr::Ints(attribute.ints.clone()),
			AttributeType::FLOATS => {
				Attr::Floats(attribute.floats.iter().map(|&f| widen(f)).collect())
			}
			AttributeType::STRINGS => {
				Attr::Strings(attribute.strings.iter().map(|s| text(s)).collect())
			}
			AttributeType::TENSOR => match attribute.t.as_ref().and_then(read) {
				Some(data) => Attr::Tensor(data),
				None => Attr::Other,
			},
			_ => Attr::Other,
		}
	}

	/// The attribute as a static value: lists become tuples, tensors scalars or nested tuples.
	pub fn to_value(&self) -> Option<Value> {
		Some(match self {
			Attr::Int(int) => Value::Int(Int::Concrete(*int)),
			Attr::Float(float) => Value::Float(FloatValue::Concrete(*float)),
			Attr::Str(text) => Value::Str(text.clone()),
			Attr::Ints(ints) => Value::Tuple(ints.iter().map(|&i| Value::Int(i.into())).collect()),
			Attr::Floats(floats) => Value::Tuple(
				floats.iter().map(|&f| Value::Float(FloatValue::Concrete(f))).collect(),
			),
			Attr::Strings(strings) => {
				Value::Tuple(strings.iter().map(|s| Value::Str(s.clone())).collect())
			}
			Attr::Tensor(data) => tensor_value(data)?,
			Attr::Other => return None,
		})
	}

	/// Equality up to element types: ints equal integral floats, floats compare as `f32`, a
	/// one-element tensor equals the same tensor of rank 0 (the fill value of `ConstantOfShape`).
	pub fn same(&self, other: &Attr) -> bool {
		match (self, other) {
			(Attr::Int(a), Attr::Float(b)) | (Attr::Float(b), Attr::Int(a)) => *a as f64 == *b,
			(Attr::Float(a), Attr::Float(b)) => same_float(*a, *b),
			(Attr::Ints(a), Attr::Floats(b)) | (Attr::Floats(b), Attr::Ints(a)) => {
				a.len() == b.len() && a.iter().zip(b).all(|(a, b)| *a as f64 == *b)
			}
			(Attr::Floats(a), Attr::Floats(b)) => {
				a.len() == b.len() && a.iter().zip(b).all(|(a, b)| same_float(*a, *b))
			}
			(Attr::Tensor(a), Attr::Tensor(b)) => same_tensor(a, b),
			(Attr::Other, _) | (_, Attr::Other) => false,
			(a, b) => a == b,
		}
	}
}

fn numbers(elements: &Elements) -> Vec<f64> {
	match elements {
		Elements::Int(values) => values.iter().map(|&v| v as f64).collect(),
		Elements::Float(values) => values.clone(),
		Elements::Bool(values) => values.iter().map(|&v| f64::from(u8::from(v))).collect(),
	}
}

pub(crate) fn same_tensor(a: &TensorData, b: &TensorData) -> bool {
	let scalar_like = |dims: &[i64]| dims.iter().all(|&d| d == 1);
	let dims_match = a.dims == b.dims || (scalar_like(&a.dims) && scalar_like(&b.dims));
	let (x, y) = (numbers(&a.elements), numbers(&b.elements));
	dims_match && x.len() == y.len() && x.iter().zip(&y).all(|(x, y)| same_float(*x, *y))
}

/// A tensor as a static value: a scalar for one element of rank 0 or 1 (the fill value of
/// `ConstantOfShape`), else a nested tuple (spec §6.5).
pub(crate) fn tensor_value(data: &TensorData) -> Option<Value> {
	let scalar = |index: usize| -> Option<Value> {
		Some(match &data.elements {
			Elements::Int(values) => Value::Int(Int::Concrete(*values.get(index)?)),
			Elements::Float(values) => Value::Float(FloatValue::Concrete(*values.get(index)?)),
			Elements::Bool(values) => Value::Bool(Some(*values.get(index)?)),
		})
	};
	if data.elements.len() == 1 && data.dims.len() <= 1 {
		return scalar(0);
	}
	fn nest(
		dims: &[i64],
		offset: &mut usize,
		scalar: &dyn Fn(usize) -> Option<Value>,
	) -> Option<Value> {
		match dims.split_first() {
			None => {
				let value = scalar(*offset)?;
				*offset += 1;
				Some(value)
			}
			Some((&count, rest)) => {
				let mut items = Vec::with_capacity(usize::try_from(count).ok()?);
				for _ in 0..count {
					items.push(nest(rest, offset, scalar)?);
				}
				Some(Value::Tuple(items))
			}
		}
	}
	nest(&data.dims, &mut 0, &scalar)
}

/// The default of the absent attribute `name` of the default-domain operator `op_type` (ONNX
/// operator docs); `spatial` is the number of spatial axes of convolutions and pools, if known.
/// `None`: the attribute has no default, so its absence differs from every value.
pub(crate) fn default(op_type: &str, name: &str, spatial: Option<usize>) -> Option<Attr> {
	let ones = || spatial.map(|n| Attr::Ints(vec![1; n]));
	let zeros = |factor: usize| spatial.map(|n| Attr::Ints(vec![0; n * factor]));
	let int = |value: i64| Some(Attr::Int(value));
	let float = |value: f64| Some(Attr::Float(value));
	let string = |value: &str| Some(Attr::Str(value.to_owned()));
	match (op_type, name) {
		("Conv" | "ConvTranspose" | "MaxPool" | "AveragePool", "auto_pad") => string("NOTSET"),
		(
			"Conv" | "ConvTranspose" | "DeformConv" | "MaxPool" | "AveragePool",
			"strides" | "dilations",
		) => ones(),
		("Conv" | "ConvTranspose" | "DeformConv" | "MaxPool" | "AveragePool", "pads") => zeros(2),
		("Conv" | "ConvTranspose" | "DeformConv", "group") => int(1),
		("DeformConv", "offset_group") => int(1),
		("ConvTranspose", "output_padding") => zeros(1),
		("MaxPool" | "AveragePool", "ceil_mode") => int(0),
		("MaxPool", "storage_order") => int(0),
		("AveragePool", "count_include_pad") => int(0),
		("BatchNormalization", "epsilon") => float(1e-5),
		("BatchNormalization", "momentum") => float(0.9),
		("BatchNormalization", "training_mode") => int(0),
		("LayerNormalization" | "RMSNormalization", "axis") => int(-1),
		(
			"LayerNormalization"
			| "GroupNormalization"
			| "RMSNormalization"
			| "InstanceNormalization",
			"epsilon",
		) => float(1e-5),
		("LayerNormalization" | "GroupNormalization" | "RMSNormalization", "stash_type") => int(1),
		("LRN", "alpha") => float(1e-4),
		("LRN", "beta") => float(0.75),
		("LRN", "bias") => float(1.0),
		("HardSigmoid", "alpha") => float(0.2),
		("HardSigmoid", "beta") => float(0.5),
		("LeakyRelu", "alpha") => float(0.01),
		("Gelu", "approximate") => string("none"),
		("Softmax" | "LogSoftmax", "axis") => int(-1),
		("Flatten", "axis") => int(1),
		("Gather" | "GatherElements" | "Split", "axis") => int(0),
		("ArgMax" | "ArgMin", "axis") => int(0),
		("ArgMax" | "ArgMin", "keepdims") => int(1),
		("ArgMax" | "ArgMin", "select_last_index") => int(0),
		("ReduceSum" | "ReduceMean" | "ReduceMax" | "ReduceMin", "keepdims") => int(1),
		("ReduceSum" | "ReduceMean" | "ReduceMax" | "ReduceMin", "noop_with_empty_axes") => int(0),
		("Trilu", "upper") => int(1),
		("TopK", "axis") => int(-1),
		("TopK", "largest" | "sorted") => int(1),
		("Pad", "mode") => string("constant"),
		("Resize", "mode") => string("nearest"),
		("Resize", "antialias" | "exclude_outside") => int(0),
		("Resize", "coordinate_transformation_mode") => string("half_pixel"),
		("Resize", "cubic_coeff_a") => float(-0.75),
		("Resize", "extrapolation_value") => float(0.0),
		("Resize", "keep_aspect_ratio_policy") => string("stretch"),
		("Resize", "nearest_mode") => string("round_prefer_floor"),
		("MaxRoiPool" | "RoiAlign", "spatial_scale") => float(1.0),
		("RoiAlign", "output_height" | "output_width") => int(1),
		("RoiAlign", "sampling_ratio") => int(0),
		("RoiAlign", "mode") => string("avg"),
		("RoiAlign", "coordinate_transformation_mode") => string("half_pixel"),
		("NonMaxSuppression", "center_point_box") => int(0),
		("ScatterND", "reduction") => string("none"),
		("DepthToSpace", "mode") => string("DCR"),
		("GridSample", "mode") => string("linear"),
		("GridSample", "padding_mode") => string("zeros"),
		("GridSample", "align_corners") => int(0),
		("DFT", "inverse" | "onesided") => int(0),
		("STFT", "onesided") => int(1),
		("Attention", "is_causal" | "qk_matmul_output_mode") => int(0),
		("Attention", "softcap") => float(0.0),
		("RotaryEmbedding", "interleaved") => int(0),
		("Reshape", "allowzero") => int(0),
		("Shape", "start") => int(0),
		("ConstantOfShape", "value") => {
			Some(Attr::Tensor(TensorData { dims: vec![1], elements: Elements::Float(vec![0.0]) }))
		}
		_ => None,
	}
}

/// The value of attribute `name` of operator `op_type` in the spelling of opset 23: `GridSample`
/// before opset 20 calls its modes `bilinear` and `bicubic`.
pub(crate) fn current_spelling(op_type: &str, name: &str, attr: Attr) -> Attr {
	match (op_type, name, &attr) {
		("GridSample", "mode", Attr::Str(mode)) if mode == "bilinear" => Attr::Str("linear".into()),
		("GridSample", "mode", Attr::Str(mode)) if mode == "bicubic" => Attr::Str("cubic".into()),
		_ => attr,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn compares_up_to_element_types() {
		assert!(Attr::Float(1e-5).same(&Attr::Float(widen(1e-5))));
		assert!(Attr::Int(2).same(&Attr::Float(2.0)));
		assert!(!Attr::Ints(vec![1, 2]).same(&Attr::Ints(vec![1])));
		let one = |dims| TensorData { dims, elements: Elements::Float(vec![1.0]) };
		assert!(Attr::Tensor(one(vec![1])).same(&Attr::Tensor(one(vec![]))));
		assert_eq!(default("MaxPool", "strides", Some(2)), Some(Attr::Ints(vec![1, 1])));
		assert_eq!(default("Conv", "kernel_shape", Some(2)), None);
		assert_eq!(default("DFT", "onesided", None), Some(Attr::Int(0)));
		assert_eq!(default("STFT", "onesided", None), Some(Attr::Int(1)));
		let bilinear = Attr::Str("bilinear".to_owned());
		assert_eq!(
			current_spelling("GridSample", "mode", bilinear),
			Attr::Str("linear".to_owned())
		);
	}

	#[test]
	fn tensors_become_nested_tuples_6_5() {
		let data = TensorData { dims: vec![2, 2], elements: Elements::Int(vec![1, 2, 3, 4]) };
		let value = tensor_value(&data).expect("a value");
		assert_eq!(value.to_string(), "((1, 2), (3, 4))");
	}
}
