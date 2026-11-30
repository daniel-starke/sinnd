//! Protobuf encoding and decoding of the ONNX messages. Field numbers follow `onnx.proto` of
//! ONNX 1.18.0; the writer writes fields in field number order and leaves out default values of
//! optional scalars. Repeated scalars are packed where `onnx.proto` declares `[packed = true]`
//! (the typed data of `TensorProto`) and unpacked otherwise (proto2 default); the reader accepts
//! both forms everywhere.

use super::*;
use crate::protobuf::{Decode, DecodeError, Encode, Field, Sink, Writer};

/// Decodes a serialized `ModelProto`.
pub fn decode_model(bytes: &[u8]) -> Result<ModelProto, DecodeError> {
	ModelProto::decode(bytes)
}

/// Serializes a `ModelProto`.
pub fn encode_model(model: &ModelProto) -> Vec<u8> {
	model.encode_to_vec()
}

// --- decoding helpers ---

fn decode_into<T: Decode>(slot: &mut T, field: Field<'_>) -> Result<(), DecodeError> {
	slot.merge(field.message()?)
}

fn push_message<T: Decode>(list: &mut Vec<T>, field: Field<'_>) -> Result<(), DecodeError> {
	let mut message = T::default();
	decode_into(&mut message, field)?;
	list.push(message);
	Ok(())
}

/// A singular embedded message: repeated occurrences merge (protobuf semantics).
fn merge_optional<T: Decode>(slot: &mut Option<T>, field: Field<'_>) -> Result<(), DecodeError> {
	decode_into(slot.get_or_insert_with(T::default), field)
}

fn merge_boxed<T: Decode>(slot: &mut Option<Box<T>>, field: Field<'_>) -> Result<(), DecodeError> {
	let boxed = slot.get_or_insert_with(Box::default);
	decode_into(&mut **boxed, field)
}

fn push_bytes(list: &mut Vec<Vec<u8>>, field: Field<'_>) -> Result<(), DecodeError> {
	list.push(field.bytes()?.to_vec());
	Ok(())
}

// --- encoding helpers ---

fn write_string<S: Sink>(writer: &mut Writer<S>, number: u32, text: &str) {
	if !text.is_empty() {
		writer.write_string(number, text);
	}
}

fn write_bytes<S: Sink>(writer: &mut Writer<S>, number: u32, bytes: &[u8]) {
	if !bytes.is_empty() {
		writer.write_bytes(number, bytes);
	}
}

fn write_int64<S: Sink>(writer: &mut Writer<S>, number: u32, value: i64) {
	if value != 0 {
		writer.write_int64(number, value);
	}
}

fn write_int32<S: Sink>(writer: &mut Writer<S>, number: u32, value: i32) {
	if value != 0 {
		writer.write_int32(number, value);
	}
}

fn write_strings<S: Sink>(writer: &mut Writer<S>, number: u32, list: &[String]) {
	for text in list {
		writer.write_string(number, text);
	}
}

fn write_byte_strings<S: Sink>(writer: &mut Writer<S>, number: u32, list: &[Vec<u8>]) {
	for bytes in list {
		writer.write_bytes(number, bytes);
	}
}

/// Unpacked repeated `int64` (proto2 default for fields without `[packed = true]`).
fn write_unpacked_int64<S: Sink>(writer: &mut Writer<S>, number: u32, list: &[i64]) {
	for &value in list {
		writer.write_int64(number, value);
	}
}

fn write_messages<S: Sink, T: Encode>(writer: &mut Writer<S>, number: u32, list: &[T]) {
	for message in list {
		writer.write_message(number, message);
	}
}

fn write_optional<S: Sink, T: Encode>(writer: &mut Writer<S>, number: u32, slot: &Option<T>) {
	if let Some(message) = slot {
		writer.write_message(number, message);
	}
}

impl<T: Encode> Encode for Box<T> {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		(**self).encode(writer);
	}
}

// --- messages ---

impl Decode for ModelProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "ModelProto";
		match field.number {
			1 => self.ir_version = field.named(M, "ir_version").int64()?,
			2 => self.producer_name = field.named(M, "producer_name").string()?,
			3 => self.producer_version = field.named(M, "producer_version").string()?,
			4 => self.domain = field.named(M, "domain").string()?,
			5 => self.model_version = field.named(M, "model_version").int64()?,
			6 => self.doc_string = field.named(M, "doc_string").string()?,
			7 => merge_optional(&mut self.graph, field.named(M, "graph"))?,
			8 => push_message(&mut self.opset_import, field.named(M, "opset_import"))?,
			14 => push_message(&mut self.metadata_props, field.named(M, "metadata_props"))?,
			25 => push_message(&mut self.functions, field.named(M, "functions"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for ModelProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_int64(writer, 1, self.ir_version);
		write_string(writer, 2, &self.producer_name);
		write_string(writer, 3, &self.producer_version);
		write_string(writer, 4, &self.domain);
		write_int64(writer, 5, self.model_version);
		write_string(writer, 6, &self.doc_string);
		write_optional(writer, 7, &self.graph);
		write_messages(writer, 8, &self.opset_import);
		write_messages(writer, 14, &self.metadata_props);
		write_messages(writer, 25, &self.functions);
	}
}

impl Decode for OperatorSetIdProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "OperatorSetIdProto";
		match field.number {
			1 => self.domain = field.named(M, "domain").string()?,
			2 => self.version = field.named(M, "version").int64()?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for OperatorSetIdProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		// the default domain is written as an empty string, as the reference writer does
		writer.write_string(1, &self.domain);
		write_int64(writer, 2, self.version);
	}
}

impl Decode for StringStringEntryProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "StringStringEntryProto";
		match field.number {
			1 => self.key = field.named(M, "key").string()?,
			2 => self.value = field.named(M, "value").string()?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for StringStringEntryProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_string(writer, 1, &self.key);
		write_string(writer, 2, &self.value);
	}
}

impl Decode for GraphProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "GraphProto";
		match field.number {
			1 => push_message(&mut self.node, field.named(M, "node"))?,
			2 => self.name = field.named(M, "name").string()?,
			5 => push_message(&mut self.initializer, field.named(M, "initializer"))?,
			10 => self.doc_string = field.named(M, "doc_string").string()?,
			11 => push_message(&mut self.input, field.named(M, "input"))?,
			12 => push_message(&mut self.output, field.named(M, "output"))?,
			13 => push_message(&mut self.value_info, field.named(M, "value_info"))?,
			15 => push_message(&mut self.sparse_initializer, field.named(M, "sparse_initializer"))?,
			16 => push_message(&mut self.metadata_props, field.named(M, "metadata_props"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for GraphProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_messages(writer, 1, &self.node);
		write_string(writer, 2, &self.name);
		write_messages(writer, 5, &self.initializer);
		write_string(writer, 10, &self.doc_string);
		write_messages(writer, 11, &self.input);
		write_messages(writer, 12, &self.output);
		write_messages(writer, 13, &self.value_info);
		write_messages(writer, 15, &self.sparse_initializer);
		write_messages(writer, 16, &self.metadata_props);
	}
}

impl Decode for NodeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "NodeProto";
		match field.number {
			1 => self.input.push(field.named(M, "input").string()?),
			2 => self.output.push(field.named(M, "output").string()?),
			3 => self.name = field.named(M, "name").string()?,
			4 => self.op_type = field.named(M, "op_type").string()?,
			5 => push_message(&mut self.attribute, field.named(M, "attribute"))?,
			6 => self.doc_string = field.named(M, "doc_string").string()?,
			7 => self.domain = field.named(M, "domain").string()?,
			8 => self.overload = field.named(M, "overload").string()?,
			9 => push_message(&mut self.metadata_props, field.named(M, "metadata_props"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for NodeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		// empty names of absent optional inputs and outputs are positional, so they are kept
		write_strings(writer, 1, &self.input);
		write_strings(writer, 2, &self.output);
		write_string(writer, 3, &self.name);
		write_string(writer, 4, &self.op_type);
		write_messages(writer, 5, &self.attribute);
		write_string(writer, 6, &self.doc_string);
		write_string(writer, 7, &self.domain);
		write_string(writer, 8, &self.overload);
		write_messages(writer, 9, &self.metadata_props);
	}
}

impl Decode for AttributeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "AttributeProto";
		match field.number {
			1 => self.name = field.named(M, "name").string()?,
			2 => self.f = field.named(M, "f").float()?,
			3 => self.i = field.named(M, "i").int64()?,
			4 => self.s = field.named(M, "s").bytes()?.to_vec(),
			5 => merge_optional(&mut self.t, field.named(M, "t"))?,
			6 => merge_boxed(&mut self.g, field.named(M, "g"))?,
			7 => field.named(M, "floats").repeated_float(&mut self.floats)?,
			8 => field.named(M, "ints").repeated_int64(&mut self.ints)?,
			9 => push_bytes(&mut self.strings, field.named(M, "strings"))?,
			10 => push_message(&mut self.tensors, field.named(M, "tensors"))?,
			11 => push_message(&mut self.graphs, field.named(M, "graphs"))?,
			13 => self.doc_string = field.named(M, "doc_string").string()?,
			14 => merge_optional(&mut self.tp, field.named(M, "tp"))?,
			15 => push_message(&mut self.type_protos, field.named(M, "type_protos"))?,
			20 => self.r#type = AttributeType(field.named(M, "type").int32()?),
			21 => self.ref_attr_name = field.named(M, "ref_attr_name").string()?,
			22 => merge_optional(&mut self.sparse_tensor, field.named(M, "sparse_tensor"))?,
			23 => push_message(&mut self.sparse_tensors, field.named(M, "sparse_tensors"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for AttributeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_string(writer, 1, &self.name);
		// the bits keep a negative zero
		if self.f.to_bits() != 0 {
			writer.write_float(2, self.f);
		}
		write_int64(writer, 3, self.i);
		write_bytes(writer, 4, &self.s);
		write_optional(writer, 5, &self.t);
		write_optional(writer, 6, &self.g);
		for &value in &self.floats {
			writer.write_float(7, value);
		}
		write_unpacked_int64(writer, 8, &self.ints);
		write_byte_strings(writer, 9, &self.strings);
		write_messages(writer, 10, &self.tensors);
		write_messages(writer, 11, &self.graphs);
		write_string(writer, 13, &self.doc_string);
		write_optional(writer, 14, &self.tp);
		write_messages(writer, 15, &self.type_protos);
		write_int32(writer, 20, self.r#type.0);
		write_string(writer, 21, &self.ref_attr_name);
		write_optional(writer, 22, &self.sparse_tensor);
		write_messages(writer, 23, &self.sparse_tensors);
	}
}

impl Decode for ValueInfoProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "ValueInfoProto";
		match field.number {
			1 => self.name = field.named(M, "name").string()?,
			2 => merge_optional(&mut self.r#type, field.named(M, "type"))?,
			3 => self.doc_string = field.named(M, "doc_string").string()?,
			4 => push_message(&mut self.metadata_props, field.named(M, "metadata_props"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for ValueInfoProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_string(writer, 1, &self.name);
		write_optional(writer, 2, &self.r#type);
		write_string(writer, 3, &self.doc_string);
		write_messages(writer, 4, &self.metadata_props);
	}
}

impl TypeProto {
	/// Decodes one member of the `oneof value`; the same member merges, another replaces it.
	fn merge_value(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "TypeProto";
		let value = match (field.number, self.value.take()) {
			(1, previous) => {
				let mut tensor = match previous {
					Some(TypeValue::Tensor(tensor)) => tensor,
					_ => TensorTypeProto::default(),
				};
				decode_into(&mut tensor, field.named(M, "tensor_type"))?;
				TypeValue::Tensor(tensor)
			}
			(4, previous) => {
				let mut sequence = match previous {
					Some(TypeValue::Sequence(sequence)) => sequence,
					_ => SequenceTypeProto::default(),
				};
				decode_into(&mut sequence, field.named(M, "sequence_type"))?;
				TypeValue::Sequence(sequence)
			}
			(5, previous) => {
				let mut map = match previous {
					Some(TypeValue::Map(map)) => map,
					_ => MapTypeProto::default(),
				};
				decode_into(&mut map, field.named(M, "map_type"))?;
				TypeValue::Map(map)
			}
			(8, previous) => {
				let mut tensor = match previous {
					Some(TypeValue::SparseTensor(tensor)) => tensor,
					_ => TensorTypeProto::default(),
				};
				decode_into(&mut tensor, field.named(M, "sparse_tensor_type"))?;
				TypeValue::SparseTensor(tensor)
			}
			(_, previous) => {
				let mut optional = match previous {
					Some(TypeValue::Optional(optional)) => optional,
					_ => OptionalTypeProto::default(),
				};
				decode_into(&mut optional, field.named(M, "optional_type"))?;
				TypeValue::Optional(optional)
			}
		};
		self.value = Some(value);
		Ok(())
	}
}

impl Decode for TypeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		match field.number {
			1 | 4 | 5 | 8 | 9 => self.merge_value(field)?,
			6 => self.denotation = field.named("TypeProto", "denotation").string()?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for TypeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		// the oneof member goes before or after `denotation` (6) by its field number
		let number = self.value.as_ref().map_or(0, TypeValue::field_number);
		if number < 6 {
			write_type_value(writer, self.value.as_ref());
		}
		write_string(writer, 6, &self.denotation);
		if number > 6 {
			write_type_value(writer, self.value.as_ref());
		}
	}
}

impl TypeValue {
	fn field_number(&self) -> u32 {
		match self {
			TypeValue::Tensor(_) => 1,
			TypeValue::Sequence(_) => 4,
			TypeValue::Map(_) => 5,
			TypeValue::SparseTensor(_) => 8,
			TypeValue::Optional(_) => 9,
		}
	}
}

fn write_type_value<S: Sink>(writer: &mut Writer<S>, value: Option<&TypeValue>) {
	match value {
		None => {}
		Some(TypeValue::Tensor(tensor)) => writer.write_message(1, tensor),
		Some(TypeValue::Sequence(sequence)) => writer.write_message(4, sequence),
		Some(TypeValue::Map(map)) => writer.write_message(5, map),
		Some(TypeValue::SparseTensor(tensor)) => writer.write_message(8, tensor),
		Some(TypeValue::Optional(optional)) => writer.write_message(9, optional),
	}
}

impl Decode for TensorTypeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "TypeProto.Tensor";
		match field.number {
			1 => self.elem_type = DataType(field.named(M, "elem_type").int32()?),
			2 => merge_optional(&mut self.shape, field.named(M, "shape"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for TensorTypeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_int32(writer, 1, self.elem_type.0);
		write_optional(writer, 2, &self.shape);
	}
}

impl Decode for SequenceTypeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		if field.number == 1 {
			merge_boxed(&mut self.elem_type, field.named("TypeProto.Sequence", "elem_type"))?;
		}
		Ok(())
	}
}

impl Encode for SequenceTypeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_optional(writer, 1, &self.elem_type);
	}
}

impl Decode for MapTypeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "TypeProto.Map";
		match field.number {
			1 => self.key_type = DataType(field.named(M, "key_type").int32()?),
			2 => merge_boxed(&mut self.value_type, field.named(M, "value_type"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for MapTypeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_int32(writer, 1, self.key_type.0);
		write_optional(writer, 2, &self.value_type);
	}
}

impl Decode for OptionalTypeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		if field.number == 1 {
			merge_boxed(&mut self.elem_type, field.named("TypeProto.Optional", "elem_type"))?;
		}
		Ok(())
	}
}

impl Encode for OptionalTypeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_optional(writer, 1, &self.elem_type);
	}
}

impl Decode for TensorShapeProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		if field.number == 1 {
			push_message(&mut self.dim, field.named("TensorShapeProto", "dim"))?;
		}
		Ok(())
	}
}

impl Encode for TensorShapeProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_messages(writer, 1, &self.dim);
	}
}

impl Decode for Dimension {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "TensorShapeProto.Dimension";
		match field.number {
			1 => {
				self.value = Some(DimensionValue::Value(field.named(M, "dim_value").int64()?));
			}
			2 => {
				self.value = Some(DimensionValue::Param(field.named(M, "dim_param").string()?));
			}
			3 => self.denotation = field.named(M, "denotation").string()?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for Dimension {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		// a oneof member is written even with its default value
		match &self.value {
			Some(DimensionValue::Value(value)) => writer.write_int64(1, *value),
			Some(DimensionValue::Param(name)) => writer.write_string(2, name),
			None => {}
		}
		write_string(writer, 3, &self.denotation);
	}
}

impl Decode for TensorProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "TensorProto";
		match field.number {
			1 => field.named(M, "dims").repeated_int64(&mut self.dims)?,
			2 => self.data_type = DataType(field.named(M, "data_type").int32()?),
			3 => merge_optional(&mut self.segment, field.named(M, "segment"))?,
			4 => field.named(M, "float_data").repeated_float(&mut self.float_data)?,
			5 => field.named(M, "int32_data").repeated_int32(&mut self.int32_data)?,
			6 => push_bytes(&mut self.string_data, field.named(M, "string_data"))?,
			7 => field.named(M, "int64_data").repeated_int64(&mut self.int64_data)?,
			8 => self.name = field.named(M, "name").string()?,
			9 => self.raw_data = field.named(M, "raw_data").bytes()?.to_vec(),
			10 => field.named(M, "double_data").repeated_double(&mut self.double_data)?,
			11 => field.named(M, "uint64_data").repeated_uint64(&mut self.uint64_data)?,
			12 => self.doc_string = field.named(M, "doc_string").string()?,
			13 => push_message(&mut self.external_data, field.named(M, "external_data"))?,
			14 => self.data_location = DataLocation(field.named(M, "data_location").int32()?),
			16 => push_message(&mut self.metadata_props, field.named(M, "metadata_props"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for TensorProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_unpacked_int64(writer, 1, &self.dims);
		write_int32(writer, 2, self.data_type.0);
		write_optional(writer, 3, &self.segment);
		writer.write_packed_float(4, &self.float_data);
		writer.write_packed_int32(5, &self.int32_data);
		write_byte_strings(writer, 6, &self.string_data);
		writer.write_packed_int64(7, &self.int64_data);
		write_string(writer, 8, &self.name);
		write_bytes(writer, 9, &self.raw_data);
		writer.write_packed_double(10, &self.double_data);
		writer.write_packed_uint64(11, &self.uint64_data);
		write_string(writer, 12, &self.doc_string);
		write_messages(writer, 13, &self.external_data);
		write_int32(writer, 14, self.data_location.0);
		write_messages(writer, 16, &self.metadata_props);
	}
}

impl Decode for TensorSegment {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "TensorProto.Segment";
		match field.number {
			1 => self.begin = field.named(M, "begin").int64()?,
			2 => self.end = field.named(M, "end").int64()?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for TensorSegment {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_int64(writer, 1, self.begin);
		write_int64(writer, 2, self.end);
	}
}

impl Decode for SparseTensorProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "SparseTensorProto";
		match field.number {
			1 => merge_optional(&mut self.values, field.named(M, "values"))?,
			2 => merge_optional(&mut self.indices, field.named(M, "indices"))?,
			3 => field.named(M, "dims").repeated_int64(&mut self.dims)?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for SparseTensorProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_optional(writer, 1, &self.values);
		write_optional(writer, 2, &self.indices);
		write_unpacked_int64(writer, 3, &self.dims);
	}
}

impl Decode for FunctionProto {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		const M: &str = "FunctionProto";
		match field.number {
			1 => self.name = field.named(M, "name").string()?,
			4 => self.input.push(field.named(M, "input").string()?),
			5 => self.output.push(field.named(M, "output").string()?),
			6 => self.attribute.push(field.named(M, "attribute").string()?),
			7 => push_message(&mut self.node, field.named(M, "node"))?,
			8 => self.doc_string = field.named(M, "doc_string").string()?,
			9 => push_message(&mut self.opset_import, field.named(M, "opset_import"))?,
			10 => self.domain = field.named(M, "domain").string()?,
			11 => push_message(&mut self.attribute_proto, field.named(M, "attribute_proto"))?,
			12 => push_message(&mut self.value_info, field.named(M, "value_info"))?,
			13 => self.overload = field.named(M, "overload").string()?,
			14 => push_message(&mut self.metadata_props, field.named(M, "metadata_props"))?,
			_ => {}
		}
		Ok(())
	}
}

impl Encode for FunctionProto {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		write_string(writer, 1, &self.name);
		write_strings(writer, 4, &self.input);
		write_strings(writer, 5, &self.output);
		write_strings(writer, 6, &self.attribute);
		write_messages(writer, 7, &self.node);
		write_string(writer, 8, &self.doc_string);
		write_messages(writer, 9, &self.opset_import);
		write_string(writer, 10, &self.domain);
		write_messages(writer, 11, &self.attribute_proto);
		write_messages(writer, 12, &self.value_info);
		write_string(writer, 13, &self.overload);
		write_messages(writer, 14, &self.metadata_props);
	}
}
