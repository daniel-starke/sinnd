//! ONNX model types: the messages of `onnx.proto` (ONNX 1.18.0) that SiNND reads and writes,
//! with their protobuf codec ([`codec`]) and a text dump for golden tests ([`dump`]).
//!
//! The structs mirror the messages field by field, with the proto field names and the field
//! number in a comment. Fields are declared in field number order, the order the writer uses.
//! Optional scalars are plain values; the writer leaves out default values (zero, empty), so an
//! explicitly written default is not kept. Presence matters only for messages (`Option`) and
//! `oneof`s (enums), e.g. a tensor type without shape (unknown rank) differs from one with an
//! empty shape (scalar). Not modeled, and skipped by the reader like unknown fields:
//! `ModelProto.training_info`, `ModelProto.configuration`, `GraphProto.quantization_annotation`
//! and `NodeProto.device_configurations`.
//!
//! Tensor data in external files (`data_location = EXTERNAL`) is kept as the `external_data`
//! entries; it is never loaded.

pub mod codec;
pub mod dump;

pub use codec::{decode_model, encode_model};
pub use dump::dump_model;

/// IR version written by default (interop §1).
pub const DEFAULT_IR_VERSION: i64 = 11;

/// Opset of the default domain written by default (interop §1).
pub const DEFAULT_OPSET: i64 = 23;

/// Element type of a tensor: `TensorProto.DataType`. Values outside the known range are kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DataType(pub i32);

impl DataType {
	pub const UNDEFINED: DataType = DataType(0);
	pub const FLOAT: DataType = DataType(1);
	pub const UINT8: DataType = DataType(2);
	pub const INT8: DataType = DataType(3);
	pub const UINT16: DataType = DataType(4);
	pub const INT16: DataType = DataType(5);
	pub const INT32: DataType = DataType(6);
	pub const INT64: DataType = DataType(7);
	pub const STRING: DataType = DataType(8);
	pub const BOOL: DataType = DataType(9);
	pub const FLOAT16: DataType = DataType(10);
	pub const DOUBLE: DataType = DataType(11);
	pub const UINT32: DataType = DataType(12);
	pub const UINT64: DataType = DataType(13);
	pub const COMPLEX64: DataType = DataType(14);
	pub const COMPLEX128: DataType = DataType(15);
	pub const BFLOAT16: DataType = DataType(16);
	pub const FLOAT8E4M3FN: DataType = DataType(17);
	pub const FLOAT8E4M3FNUZ: DataType = DataType(18);
	pub const FLOAT8E5M2: DataType = DataType(19);
	pub const FLOAT8E5M2FNUZ: DataType = DataType(20);
	pub const UINT4: DataType = DataType(21);
	pub const INT4: DataType = DataType(22);
	pub const FLOAT4E2M1: DataType = DataType(23);
	pub const FLOAT8E8M0: DataType = DataType(24);

	const NAMES: [&'static str; 25] = [
		"undefined",
		"float",
		"uint8",
		"int8",
		"uint16",
		"int16",
		"int32",
		"int64",
		"string",
		"bool",
		"float16",
		"double",
		"uint32",
		"uint64",
		"complex64",
		"complex128",
		"bfloat16",
		"float8e4m3fn",
		"float8e4m3fnuz",
		"float8e5m2",
		"float8e5m2fnuz",
		"uint4",
		"int4",
		"float4e2m1",
		"float8e8m0",
	];

	/// Lower-case name as in the ONNX text syntax (`float`, `int64`), `None` if unknown.
	pub fn name(self) -> Option<&'static str> {
		usize::try_from(self.0).ok().and_then(|index| Self::NAMES.get(index).copied())
	}

	/// The type with the lower-case `name`.
	pub fn from_name(name: &str) -> Option<DataType> {
		let index = Self::NAMES.iter().position(|&known| known == name)?;
		i32::try_from(index).ok().map(DataType)
	}
}

impl std::fmt::Display for DataType {
	fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
		match self.name() {
			Some(name) => f.write_str(name),
			None => write!(f, "type {}", self.0),
		}
	}
}

/// Kind of an attribute value: `AttributeProto.AttributeType`. Unknown values are kept.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AttributeType(pub i32);

impl AttributeType {
	pub const UNDEFINED: AttributeType = AttributeType(0);
	pub const FLOAT: AttributeType = AttributeType(1);
	pub const INT: AttributeType = AttributeType(2);
	pub const STRING: AttributeType = AttributeType(3);
	pub const TENSOR: AttributeType = AttributeType(4);
	pub const GRAPH: AttributeType = AttributeType(5);
	pub const FLOATS: AttributeType = AttributeType(6);
	pub const INTS: AttributeType = AttributeType(7);
	pub const STRINGS: AttributeType = AttributeType(8);
	pub const TENSORS: AttributeType = AttributeType(9);
	pub const GRAPHS: AttributeType = AttributeType(10);
	pub const SPARSE_TENSOR: AttributeType = AttributeType(11);
	pub const SPARSE_TENSORS: AttributeType = AttributeType(12);
	pub const TYPE_PROTO: AttributeType = AttributeType(13);
	pub const TYPE_PROTOS: AttributeType = AttributeType(14);
}

/// Where tensor data is stored: `TensorProto.DataLocation`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DataLocation(pub i32);

impl DataLocation {
	pub const DEFAULT: DataLocation = DataLocation(0);
	pub const EXTERNAL: DataLocation = DataLocation(1);
}

/// `ModelProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ModelProto {
	pub ir_version: i64,                             // 1
	pub producer_name: String,                       // 2
	pub producer_version: String,                    // 3
	pub domain: String,                              // 4
	pub model_version: i64,                          // 5
	pub doc_string: String,                          // 6
	pub graph: Option<GraphProto>,                   // 7
	pub opset_import: Vec<OperatorSetIdProto>,       // 8
	pub metadata_props: Vec<StringStringEntryProto>, // 14
	pub functions: Vec<FunctionProto>,               // 25
}

/// `OperatorSetIdProto`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OperatorSetIdProto {
	pub domain: String, // 1
	pub version: i64,   // 2
}

/// `StringStringEntryProto`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StringStringEntryProto {
	pub key: String,   // 1
	pub value: String, // 2
}

/// `GraphProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphProto {
	pub node: Vec<NodeProto>,                        // 1
	pub name: String,                                // 2
	pub initializer: Vec<TensorProto>,               // 5
	pub doc_string: String,                          // 10
	pub input: Vec<ValueInfoProto>,                  // 11
	pub output: Vec<ValueInfoProto>,                 // 12
	pub value_info: Vec<ValueInfoProto>,             // 13
	pub sparse_initializer: Vec<SparseTensorProto>,  // 15
	pub metadata_props: Vec<StringStringEntryProto>, // 16
}

/// `NodeProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NodeProto {
	pub input: Vec<String>,                          // 1
	pub output: Vec<String>,                         // 2
	pub name: String,                                // 3
	pub op_type: String,                             // 4
	pub attribute: Vec<AttributeProto>,              // 5
	pub doc_string: String,                          // 6
	pub domain: String,                              // 7
	pub overload: String,                            // 8
	pub metadata_props: Vec<StringStringEntryProto>, // 9
}

/// `AttributeProto`. `type` tells which value field is in use.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AttributeProto {
	pub name: String,                             // 1
	pub f: f32,                                   // 2
	pub i: i64,                                   // 3
	pub s: Vec<u8>,                               // 4
	pub t: Option<TensorProto>,                   // 5
	pub g: Option<Box<GraphProto>>,               // 6
	pub floats: Vec<f32>,                         // 7
	pub ints: Vec<i64>,                           // 8
	pub strings: Vec<Vec<u8>>,                    // 9
	pub tensors: Vec<TensorProto>,                // 10
	pub graphs: Vec<GraphProto>,                  // 11
	pub doc_string: String,                       // 13
	pub tp: Option<TypeProto>,                    // 14
	pub type_protos: Vec<TypeProto>,              // 15
	pub r#type: AttributeType,                    // 20
	pub ref_attr_name: String,                    // 21
	pub sparse_tensor: Option<SparseTensorProto>, // 22
	pub sparse_tensors: Vec<SparseTensorProto>,   // 23
}

impl AttributeProto {
	fn named(name: &str, kind: AttributeType) -> Self {
		AttributeProto { name: name.to_owned(), r#type: kind, ..AttributeProto::default() }
	}

	pub fn float(name: &str, value: f32) -> Self {
		AttributeProto { f: value, ..Self::named(name, AttributeType::FLOAT) }
	}

	pub fn int(name: &str, value: i64) -> Self {
		AttributeProto { i: value, ..Self::named(name, AttributeType::INT) }
	}

	pub fn string(name: &str, value: &str) -> Self {
		AttributeProto { s: value.as_bytes().to_vec(), ..Self::named(name, AttributeType::STRING) }
	}

	pub fn tensor(name: &str, value: TensorProto) -> Self {
		AttributeProto { t: Some(value), ..Self::named(name, AttributeType::TENSOR) }
	}

	pub fn graph(name: &str, value: GraphProto) -> Self {
		AttributeProto { g: Some(Box::new(value)), ..Self::named(name, AttributeType::GRAPH) }
	}

	pub fn floats(name: &str, values: Vec<f32>) -> Self {
		AttributeProto { floats: values, ..Self::named(name, AttributeType::FLOATS) }
	}

	pub fn ints(name: &str, values: Vec<i64>) -> Self {
		AttributeProto { ints: values, ..Self::named(name, AttributeType::INTS) }
	}

	pub fn strings(name: &str, values: &[&str]) -> Self {
		let strings = values.iter().map(|value| value.as_bytes().to_vec()).collect();
		AttributeProto { strings, ..Self::named(name, AttributeType::STRINGS) }
	}

	/// A reference to an attribute of the enclosing function (`ref_attr_name`).
	pub fn reference(name: &str, kind: AttributeType, referenced: &str) -> Self {
		AttributeProto { ref_attr_name: referenced.to_owned(), ..Self::named(name, kind) }
	}
}

/// `ValueInfoProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ValueInfoProto {
	pub name: String,                                // 1
	pub r#type: Option<TypeProto>,                   // 2
	pub doc_string: String,                          // 3
	pub metadata_props: Vec<StringStringEntryProto>, // 4
}

impl ValueInfoProto {
	/// A tensor value; `shape` `None` is an unknown rank.
	pub fn tensor(name: &str, elem_type: DataType, shape: Option<TensorShapeProto>) -> Self {
		ValueInfoProto {
			name: name.to_owned(),
			r#type: Some(TypeProto::tensor(elem_type, shape)),
			..ValueInfoProto::default()
		}
	}
}

/// `TypeProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TypeProto {
	/// `oneof value`: fields 1, 4, 5, 8, 9.
	pub value: Option<TypeValue>,
	pub denotation: String, // 6
}

impl TypeProto {
	pub fn tensor(elem_type: DataType, shape: Option<TensorShapeProto>) -> Self {
		TypeProto {
			value: Some(TypeValue::Tensor(TensorTypeProto { elem_type, shape })),
			denotation: String::new(),
		}
	}
}

/// The `oneof value` of `TypeProto`.
#[derive(Clone, Debug, PartialEq)]
pub enum TypeValue {
	Tensor(TensorTypeProto),       // 1 tensor_type
	Sequence(SequenceTypeProto),   // 4 sequence_type
	Map(MapTypeProto),             // 5 map_type
	SparseTensor(TensorTypeProto), // 8 sparse_tensor_type
	Optional(OptionalTypeProto),   // 9 optional_type
}

/// `TypeProto.Tensor`, also used for `TypeProto.SparseTensor` (same fields).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TensorTypeProto {
	pub elem_type: DataType,             // 1
	pub shape: Option<TensorShapeProto>, // 2
}

/// `TypeProto.Sequence`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequenceTypeProto {
	pub elem_type: Option<Box<TypeProto>>, // 1
}

/// `TypeProto.Map`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MapTypeProto {
	pub key_type: DataType,                 // 1
	pub value_type: Option<Box<TypeProto>>, // 2
}

/// `TypeProto.Optional`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OptionalTypeProto {
	pub elem_type: Option<Box<TypeProto>>, // 1
}

/// `TensorShapeProto`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorShapeProto {
	pub dim: Vec<Dimension>, // 1
}

impl TensorShapeProto {
	pub fn new(dim: Vec<Dimension>) -> Self {
		TensorShapeProto { dim }
	}
}

/// `TensorShapeProto.Dimension`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Dimension {
	/// `oneof value`: fields 1 and 2; `None` is an unknown dim.
	pub value: Option<DimensionValue>,
	pub denotation: String, // 3
}

impl Dimension {
	pub fn value(value: i64) -> Self {
		Dimension { value: Some(DimensionValue::Value(value)), denotation: String::new() }
	}

	pub fn param(name: &str) -> Self {
		Dimension { value: Some(DimensionValue::Param(name.to_owned())), denotation: String::new() }
	}

	pub fn unknown() -> Self {
		Dimension::default()
	}
}

/// The `oneof value` of `TensorShapeProto.Dimension`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DimensionValue {
	Value(i64),    // 1 dim_value
	Param(String), // 2 dim_param
}

/// `TensorProto`. The data is in `raw_data` (little endian) or in the typed field the data
/// type selects.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TensorProto {
	pub dims: Vec<i64>,                              // 1
	pub data_type: DataType,                         // 2
	pub segment: Option<TensorSegment>,              // 3
	pub float_data: Vec<f32>,                        // 4
	pub int32_data: Vec<i32>,                        // 5
	pub string_data: Vec<Vec<u8>>,                   // 6
	pub int64_data: Vec<i64>,                        // 7
	pub name: String,                                // 8
	pub raw_data: Vec<u8>,                           // 9
	pub double_data: Vec<f64>,                       // 10
	pub uint64_data: Vec<u64>,                       // 11
	pub doc_string: String,                          // 12
	pub external_data: Vec<StringStringEntryProto>,  // 13
	pub data_location: DataLocation,                 // 14
	pub metadata_props: Vec<StringStringEntryProto>, // 16
}

/// `TensorProto.Segment`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TensorSegment {
	pub begin: i64, // 1
	pub end: i64,   // 2
}

/// `SparseTensorProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SparseTensorProto {
	pub values: Option<TensorProto>,  // 1
	pub indices: Option<TensorProto>, // 2
	pub dims: Vec<i64>,               // 3
}

/// `FunctionProto`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FunctionProto {
	pub name: String,                                // 1
	pub input: Vec<String>,                          // 4
	pub output: Vec<String>,                         // 5
	pub attribute: Vec<String>,                      // 6
	pub node: Vec<NodeProto>,                        // 7
	pub doc_string: String,                          // 8
	pub opset_import: Vec<OperatorSetIdProto>,       // 9
	pub domain: String,                              // 10
	pub attribute_proto: Vec<AttributeProto>,        // 11
	pub value_info: Vec<ValueInfoProto>,             // 12
	pub overload: String,                            // 13
	pub metadata_props: Vec<StringStringEntryProto>, // 14
}

#[cfg(test)]
mod tests;
