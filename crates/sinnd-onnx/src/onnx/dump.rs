//! Text dump of ONNX models for golden tests and debugging, close to the ONNX text syntax of
//! `onnx.printer`:
//!
//! ```text
//! ir_version: 11, opset_import: ["": 23]
//!
//! graph Model (
//!     x: float[N, 784]
//!     fc.weight: float[784, 10]
//! ) => (
//!     y: float[N, 10]
//! ) {
//!     [Model/y] y = MatMul(x, fc.weight)
//!         metadata: sinnd.label = "head"
//! }
//! ```
//!
//! Every modeled field appears: properties of an element (doc strings, metadata, value infos,
//! initializers, graph attributes) follow it on lines indented one level deeper. Names print bare
//! if they consist of letters, digits and `_ . / # : [ ] -`, else quoted. Tensors with more than
//! 16 values show the first 8, the count and an FNV-1a hash of all their data. The output is
//! deterministic; it is not meant to be parsed back.

use super::*;
use std::fmt::Write as _;

/// Tensors with at most this many values print all of them.
const ALL_VALUES_UP_TO: usize = 16;

/// Values printed of larger tensors.
const LEADING_VALUES: usize = 8;

const INDENT: &str = "    ";

/// Dumps a model as text, ending with a newline.
pub fn dump_model(model: &ModelProto) -> String {
	let mut dumper = Dumper { out: String::new(), depth: 0 };
	dumper.model(model);
	dumper.out
}

/// Dumps a graph as text, ending with a newline.
pub fn dump_graph(graph: &GraphProto) -> String {
	let mut dumper = Dumper { out: String::new(), depth: 0 };
	dumper.graph("", graph);
	dumper.out
}

struct Dumper {
	out: String,
	depth: usize,
}

impl Dumper {
	fn line(&mut self, text: &str) {
		for _ in 0..self.depth {
			self.out.push_str(INDENT);
		}
		self.out.push_str(text);
		self.out.push('\n');
	}

	fn indented(&mut self, body: impl FnOnce(&mut Self)) {
		self.depth += 1;
		body(self);
		self.depth -= 1;
	}

	fn model(&mut self, model: &ModelProto) {
		self.line(&format!(
			"ir_version: {}, opset_import: {}",
			model.ir_version,
			opset_list(&model.opset_import)
		));
		if !model.producer_name.is_empty() {
			self.line(&format!("producer_name: {}", quote(&model.producer_name)));
		}
		if !model.producer_version.is_empty() {
			self.line(&format!("producer_version: {}", quote(&model.producer_version)));
		}
		if !model.domain.is_empty() {
			self.line(&format!("domain: {}", quote(&model.domain)));
		}
		if model.model_version != 0 {
			self.line(&format!("model_version: {}", model.model_version));
		}
		self.doc_and_metadata(&model.doc_string, &model.metadata_props);
		if let Some(graph) = &model.graph {
			self.out.push('\n');
			self.graph("", graph);
		}
		for function in &model.functions {
			self.out.push('\n');
			self.function(function);
		}
	}

	fn doc_and_metadata(&mut self, doc_string: &str, metadata: &[StringStringEntryProto]) {
		if !doc_string.is_empty() {
			self.line(&format!("doc_string: {}", quote(doc_string)));
		}
		for entry in metadata {
			self.line(&metadata_text(entry));
		}
	}

	/// A graph; `prefix` comes before the keyword (`then_branch: `).
	fn graph(&mut self, prefix: &str, graph: &GraphProto) {
		let mut pending = format!("{prefix}graph {} ", name(&graph.name));
		if graph.input.is_empty() {
			pending.push_str("() => ");
		} else {
			self.line(&format!("{pending}("));
			self.indented(|dumper| {
				graph.input.iter().for_each(|value| dumper.value_info("", value))
			});
			pending = ") => ".to_owned();
		}
		if graph.output.is_empty() {
			self.line(&format!("{pending}() {{"));
		} else {
			self.line(&format!("{pending}("));
			self.indented(|dumper| {
				graph.output.iter().for_each(|value| dumper.value_info("", value))
			});
			self.line(") {");
		}
		self.indented(|dumper| {
			dumper.doc_and_metadata(&graph.doc_string, &graph.metadata_props);
			for tensor in &graph.initializer {
				dumper.initializer(tensor);
			}
			for sparse in &graph.sparse_initializer {
				dumper.line(&format!("sparse_initializer {}", sparse_text(sparse)));
			}
			for value in &graph.value_info {
				dumper.value_info("value_info ", value);
			}
			for node in &graph.node {
				dumper.node(node);
			}
		});
		self.line("}");
	}

	fn value_info(&mut self, prefix: &str, value: &ValueInfoProto) {
		let kind = value.r#type.as_ref().map_or_else(|| "?".to_owned(), type_text);
		self.line(&format!("{prefix}{}: {kind}", name(&value.name)));
		self.indented(|dumper| dumper.doc_and_metadata(&value.doc_string, &value.metadata_props));
	}

	fn initializer(&mut self, tensor: &TensorProto) {
		self.line(&format!("initializer {}: {}", name(&tensor.name), tensor_body(tensor)));
		self.indented(|dumper| {
			dumper.doc_and_metadata(&tensor.doc_string, &tensor.metadata_props);
		});
	}

	fn node(&mut self, node: &NodeProto) {
		let mut text = String::new();
		if !node.name.is_empty() {
			let _ = write!(text, "[{}] ", name(&node.name));
		}
		if !node.output.is_empty() {
			let outputs: Vec<String> = node.output.iter().map(|output| name(output)).collect();
			let _ = write!(text, "{} = ", outputs.join(", "));
		}
		text.push_str(&operator_name(&node.domain, &node.op_type, &node.overload));
		let inline: Vec<String> = node
			.attribute
			.iter()
			.filter_map(|attribute| attribute_inline(attribute).map(|value| (attribute, value)))
			.map(|(attribute, value)| format!("{}: {value}", name(&attribute.name)))
			.collect();
		if !inline.is_empty() {
			let _ = write!(text, "<{}>", inline.join(", "));
		}
		let inputs: Vec<String> = node.input.iter().map(|input| name(input)).collect();
		let _ = write!(text, "({})", inputs.join(", "));
		self.line(&text);
		self.indented(|dumper| {
			dumper.doc_and_metadata(&node.doc_string, &node.metadata_props);
			for attribute in &node.attribute {
				dumper.attribute_properties(attribute);
			}
		});
	}

	/// The parts of an attribute that do not fit on the node line: graphs and doc strings.
	fn attribute_properties(&mut self, attribute: &AttributeProto) {
		let attribute_name = name(&attribute.name);
		if attribute.ref_attr_name.is_empty() {
			match attribute_kind(attribute) {
				AttributeType::GRAPH => {
					let empty = GraphProto::default();
					let graph = attribute.g.as_deref().unwrap_or(&empty);
					self.graph(&format!("{attribute_name}: "), graph);
				}
				AttributeType::GRAPHS => {
					for (index, graph) in attribute.graphs.iter().enumerate() {
						self.graph(&format!("{attribute_name}[{index}]: "), graph);
					}
				}
				_ => {}
			}
		}
		if !attribute.doc_string.is_empty() {
			self.line(&format!("{attribute_name} doc_string: {}", quote(&attribute.doc_string)));
		}
	}

	fn function(&mut self, function: &FunctionProto) {
		let mut head = format!(
			"function {}",
			operator_name(&function.domain, &function.name, &function.overload)
		);
		let mut attributes: Vec<String> = function.attribute.iter().map(|a| name(a)).collect();
		for attribute in &function.attribute_proto {
			let value = attribute_inline(attribute).unwrap_or_else(|| "graph".to_owned());
			attributes.push(format!("{}: {value}", name(&attribute.name)));
		}
		if !attributes.is_empty() {
			let _ = write!(head, "<{}>", attributes.join(", "));
		}
		let inputs: Vec<String> = function.input.iter().map(|input| name(input)).collect();
		let outputs: Vec<String> = function.output.iter().map(|output| name(output)).collect();
		self.line(&format!("{head}({}) => ({}) {{", inputs.join(", "), outputs.join(", ")));
		self.indented(|dumper| {
			dumper.line(&format!("opset_import: {}", opset_list(&function.opset_import)));
			dumper.doc_and_metadata(&function.doc_string, &function.metadata_props);
			for attribute in &function.attribute_proto {
				dumper.attribute_properties(attribute);
			}
			for value in &function.value_info {
				dumper.value_info("value_info ", value);
			}
			for node in &function.node {
				dumper.node(node);
			}
		});
		self.line("}");
	}
}

fn opset_list(opsets: &[OperatorSetIdProto]) -> String {
	let entries: Vec<String> =
		opsets.iter().map(|opset| format!("{}: {}", quote(&opset.domain), opset.version)).collect();
	format!("[{}]", entries.join(", "))
}

fn metadata_text(entry: &StringStringEntryProto) -> String {
	format!("metadata: {} = {}", name(&entry.key), quote(&entry.value))
}

/// `domain.Op:overload`, as the ONNX text syntax writes qualified operators.
fn operator_name(domain: &str, op_type: &str, overload: &str) -> String {
	let mut text = String::new();
	if !domain.is_empty() {
		text.push_str(&name(domain));
		text.push('.');
	}
	text.push_str(&name(op_type));
	if !overload.is_empty() {
		text.push(':');
		text.push_str(&name(overload));
	}
	text
}

/// A name bare if it is unambiguous, else quoted.
fn name(text: &str) -> String {
	let bare = !text.is_empty()
		&& text.chars().all(|c| {
			c.is_alphanumeric() || matches!(c, '_' | '.' | '/' | '#' | ':' | '[' | ']' | '-')
		});
	if bare { text.to_owned() } else { quote(text) }
}

fn quote(text: &str) -> String {
	quote_bytes(text.as_bytes())
}

/// A quoted string; bytes that are not UTF-8 print as `\xNN`.
fn quote_bytes(bytes: &[u8]) -> String {
	let mut out = String::from("\"");
	let mut rest = bytes;
	while !rest.is_empty() {
		let (valid, invalid) = match std::str::from_utf8(rest) {
			Ok(text) => (text, &[][..]),
			Err(error) => {
				let (valid, after) = rest.split_at(error.valid_up_to());
				let invalid_len = error.error_len().unwrap_or(after.len());
				let (invalid, remaining) = after.split_at(invalid_len.min(after.len()));
				rest = remaining;
				(std::str::from_utf8(valid).unwrap_or_default(), invalid)
			}
		};
		for ch in valid.chars() {
			match ch {
				'\\' => out.push_str("\\\\"),
				'"' => out.push_str("\\\""),
				'\n' => out.push_str("\\n"),
				'\r' => out.push_str("\\r"),
				'\t' => out.push_str("\\t"),
				c if c.is_control() => {
					let _ = write!(out, "\\u{{{:x}}}", u32::from(c));
				}
				c => out.push(c),
			}
		}
		for byte in invalid {
			let _ = write!(out, "\\x{byte:02x}");
		}
		if invalid.is_empty() {
			break;
		}
	}
	out.push('"');
	out
}

fn data_type_text(data_type: DataType) -> String {
	data_type.name().map_or_else(|| format!("dtype{}", data_type.0), str::to_owned)
}

fn type_text(kind: &TypeProto) -> String {
	let nested =
		|inner: &Option<Box<TypeProto>>| inner.as_deref().map_or_else(|| "?".to_owned(), type_text);
	let mut text = match &kind.value {
		None => "?".to_owned(),
		Some(TypeValue::Tensor(tensor)) => tensor_type_text(tensor),
		Some(TypeValue::Sequence(sequence)) => format!("seq({})", nested(&sequence.elem_type)),
		Some(TypeValue::Map(map)) => {
			format!("map({}, {})", data_type_text(map.key_type), nested(&map.value_type))
		}
		Some(TypeValue::SparseTensor(tensor)) => {
			format!("sparse_tensor({})", tensor_type_text(tensor))
		}
		Some(TypeValue::Optional(optional)) => format!("optional({})", nested(&optional.elem_type)),
	};
	if !kind.denotation.is_empty() {
		let _ = write!(text, " @{}", quote(&kind.denotation));
	}
	text
}

/// `float[N, 784]`; without shape (unknown rank) only the element type.
fn tensor_type_text(tensor: &TensorTypeProto) -> String {
	let mut text = data_type_text(tensor.elem_type);
	if let Some(shape) = &tensor.shape {
		let dims: Vec<String> = shape.dim.iter().map(dimension_text).collect();
		let _ = write!(text, "[{}]", dims.join(", "));
	}
	text
}

fn dimension_text(dimension: &Dimension) -> String {
	let mut text = match &dimension.value {
		Some(DimensionValue::Value(value)) => value.to_string(),
		Some(DimensionValue::Param(param)) => name(param),
		None => "?".to_owned(),
	};
	if !dimension.denotation.is_empty() {
		let _ = write!(text, "@{}", quote(&dimension.denotation));
	}
	text
}

/// The kind an attribute value has: its `type`, or for files that leave it out the first value
/// field that is set.
fn attribute_kind(attribute: &AttributeProto) -> AttributeType {
	if attribute.r#type != AttributeType::UNDEFINED {
		return attribute.r#type;
	}
	let candidates = [
		(attribute.f.to_bits() != 0, AttributeType::FLOAT),
		(attribute.i != 0, AttributeType::INT),
		(!attribute.s.is_empty(), AttributeType::STRING),
		(attribute.t.is_some(), AttributeType::TENSOR),
		(attribute.g.is_some(), AttributeType::GRAPH),
		(!attribute.floats.is_empty(), AttributeType::FLOATS),
		(!attribute.ints.is_empty(), AttributeType::INTS),
		(!attribute.strings.is_empty(), AttributeType::STRINGS),
		(!attribute.tensors.is_empty(), AttributeType::TENSORS),
		(!attribute.graphs.is_empty(), AttributeType::GRAPHS),
		(attribute.sparse_tensor.is_some(), AttributeType::SPARSE_TENSOR),
		(!attribute.sparse_tensors.is_empty(), AttributeType::SPARSE_TENSORS),
		(attribute.tp.is_some(), AttributeType::TYPE_PROTO),
		(!attribute.type_protos.is_empty(), AttributeType::TYPE_PROTOS),
	];
	candidates.iter().find(|(set, _)| *set).map_or(AttributeType::UNDEFINED, |(_, kind)| *kind)
}

fn float_text(value: f32) -> String {
	format!("{value:?}")
}

fn double_text(value: f64) -> String {
	format!("{value:?}")
}

/// The value of an attribute on the node line, `None` for graphs (printed as properties).
fn attribute_inline(attribute: &AttributeProto) -> Option<String> {
	if !attribute.ref_attr_name.is_empty() {
		return Some(format!("@{}", name(&attribute.ref_attr_name)));
	}
	let list = |items: Vec<String>| format!("[{}]", items.join(", "));
	let text = match attribute_kind(attribute) {
		AttributeType::FLOAT => float_text(attribute.f),
		AttributeType::INT => attribute.i.to_string(),
		AttributeType::STRING => quote_bytes(&attribute.s),
		AttributeType::TENSOR => attribute.t.as_ref().map_or_else(|| "?".to_owned(), inline_tensor),
		AttributeType::GRAPH | AttributeType::GRAPHS => return None,
		AttributeType::FLOATS => list(attribute.floats.iter().map(|&v| float_text(v)).collect()),
		AttributeType::INTS => list(attribute.ints.iter().map(i64::to_string).collect()),
		AttributeType::STRINGS => list(attribute.strings.iter().map(|s| quote_bytes(s)).collect()),
		AttributeType::TENSORS => list(attribute.tensors.iter().map(inline_tensor).collect()),
		AttributeType::SPARSE_TENSOR => {
			attribute.sparse_tensor.as_ref().map_or_else(|| "?".to_owned(), sparse_text)
		}
		AttributeType::SPARSE_TENSORS => {
			list(attribute.sparse_tensors.iter().map(sparse_text).collect())
		}
		AttributeType::TYPE_PROTO => {
			attribute.tp.as_ref().map_or_else(|| "?".to_owned(), type_text)
		}
		AttributeType::TYPE_PROTOS => list(attribute.type_protos.iter().map(type_text).collect()),
		AttributeType::UNDEFINED => "?".to_owned(),
		AttributeType(other) => format!("<type {other}>"),
	};
	Some(text)
}

/// A tensor inside a line: name, body and the properties an initializer prints on own lines.
fn inline_tensor(tensor: &TensorProto) -> String {
	let mut text = String::new();
	if !tensor.name.is_empty() {
		let _ = write!(text, "{}: ", name(&tensor.name));
	}
	text.push_str(&tensor_body(tensor));
	let mut properties = Vec::new();
	if !tensor.doc_string.is_empty() {
		properties.push(format!("doc_string: {}", quote(&tensor.doc_string)));
	}
	properties.extend(tensor.metadata_props.iter().map(metadata_text));
	if !properties.is_empty() {
		let _ = write!(text, " ({})", properties.join(", "));
	}
	text
}

fn sparse_text(sparse: &SparseTensorProto) -> String {
	let part = |tensor: &Option<TensorProto>| {
		tensor.as_ref().map_or_else(|| "?".to_owned(), inline_tensor)
	};
	let dims: Vec<String> = sparse.dims.iter().map(i64::to_string).collect();
	format!(
		"sparse([{}], values: {}, indices: {})",
		dims.join(", "),
		part(&sparse.values),
		part(&sparse.indices)
	)
}

/// `float[2, 3] {1.0, ...}`: type, dims, segment, location and data.
fn tensor_body(tensor: &TensorProto) -> String {
	let dims: Vec<String> = tensor.dims.iter().map(i64::to_string).collect();
	let mut text = format!("{}[{}]", data_type_text(tensor.data_type), dims.join(", "));
	if let Some(segment) = &tensor.segment {
		let _ = write!(text, " segment({}, {})", segment.begin, segment.end);
	}
	match tensor.data_location {
		DataLocation::DEFAULT | DataLocation::EXTERNAL => {}
		DataLocation(other) => {
			let _ = write!(text, " data_location({other})");
		}
	}
	if tensor.data_location == DataLocation::EXTERNAL || !tensor.external_data.is_empty() {
		let entries: Vec<String> = tensor
			.external_data
			.iter()
			.map(|entry| format!("{}: {}", name(&entry.key), quote(&entry.value)))
			.collect();
		let _ = write!(text, " external({})", entries.join(", "));
	}
	let mut parts: Vec<(&str, String)> = Vec::new();
	if !tensor.raw_data.is_empty() {
		parts.push(("raw_data", raw_values(tensor.data_type, &tensor.raw_data)));
	}
	if !tensor.float_data.is_empty() {
		let mut hash = Fnv::new();
		tensor.float_data.iter().for_each(|v| hash.write(&v.to_le_bytes()));
		parts.push(("float_data", values(&tensor.float_data, |&v| float_text(v), hash.finish())));
	}
	if !tensor.int32_data.is_empty() {
		let mut hash = Fnv::new();
		tensor.int32_data.iter().for_each(|v| hash.write(&v.to_le_bytes()));
		parts.push(("int32_data", values(&tensor.int32_data, i32::to_string, hash.finish())));
	}
	if !tensor.string_data.is_empty() {
		let mut hash = Fnv::new();
		for string in &tensor.string_data {
			hash.write(&(string.len() as u64).to_le_bytes());
			hash.write(string);
		}
		parts.push(("string_data", values(&tensor.string_data, |s| quote_bytes(s), hash.finish())));
	}
	if !tensor.int64_data.is_empty() {
		let mut hash = Fnv::new();
		tensor.int64_data.iter().for_each(|v| hash.write(&v.to_le_bytes()));
		parts.push(("int64_data", values(&tensor.int64_data, i64::to_string, hash.finish())));
	}
	if !tensor.double_data.is_empty() {
		let mut hash = Fnv::new();
		tensor.double_data.iter().for_each(|v| hash.write(&v.to_le_bytes()));
		parts
			.push(("double_data", values(&tensor.double_data, |&v| double_text(v), hash.finish())));
	}
	if !tensor.uint64_data.is_empty() {
		let mut hash = Fnv::new();
		tensor.uint64_data.iter().for_each(|v| hash.write(&v.to_le_bytes()));
		parts.push(("uint64_data", values(&tensor.uint64_data, u64::to_string, hash.finish())));
	}
	match parts.as_slice() {
		[] if tensor.external_data.is_empty() => text.push_str(" {}"),
		[] => {}
		[(_, data)] => {
			let _ = write!(text, " {data}");
		}
		_ => {
			for (label, data) in &parts {
				let _ = write!(text, " {label} {data}");
			}
		}
	}
	text
}

/// `{a, b, c}`, or for long lists the leading values, the count and the hash of all data.
fn values<T>(items: &[T], format: impl Fn(&T) -> String, hash: u64) -> String {
	if items.len() <= ALL_VALUES_UP_TO {
		let shown: Vec<String> = items.iter().map(format).collect();
		return format!("{{{}}}", shown.join(", "));
	}
	let shown: Vec<String> = items.iter().take(LEADING_VALUES).map(format).collect();
	format!("{{{}, ... ({} values, fnv1a {hash:016x})}}", shown.join(", "), items.len())
}

/// `raw_data` decoded as little-endian values of the data type. Types without a plain numeric
/// form (16-bit and 8-bit floats, 4-bit packs, strings) and lengths that do not fit the element
/// size print as hex bytes or words.
fn raw_values(data_type: DataType, raw: &[u8]) -> String {
	let mut hash = Fnv::new();
	hash.write(raw);
	let hash = hash.finish();
	fn words<const N: usize>(raw: &[u8]) -> Vec<[u8; N]> {
		raw.chunks_exact(N).map(|chunk| chunk.try_into().unwrap_or([0; N])).collect()
	}
	let fits = |size: usize| raw.len() % size == 0;
	match data_type {
		DataType::FLOAT | DataType::COMPLEX64 if fits(4) => {
			values(&words::<4>(raw), |w| float_text(f32::from_le_bytes(*w)), hash)
		}
		DataType::DOUBLE | DataType::COMPLEX128 if fits(8) => {
			values(&words::<8>(raw), |w| double_text(f64::from_le_bytes(*w)), hash)
		}
		DataType::INT8 => values(raw, |&b| (b as i8).to_string(), hash),
		DataType::UINT8 | DataType::BOOL => values(raw, u8::to_string, hash),
		DataType::INT16 if fits(2) => {
			values(&words::<2>(raw), |w| i16::from_le_bytes(*w).to_string(), hash)
		}
		DataType::UINT16 if fits(2) => {
			values(&words::<2>(raw), |w| u16::from_le_bytes(*w).to_string(), hash)
		}
		DataType::INT32 if fits(4) => {
			values(&words::<4>(raw), |w| i32::from_le_bytes(*w).to_string(), hash)
		}
		DataType::UINT32 if fits(4) => {
			values(&words::<4>(raw), |w| u32::from_le_bytes(*w).to_string(), hash)
		}
		DataType::INT64 if fits(8) => {
			values(&words::<8>(raw), |w| i64::from_le_bytes(*w).to_string(), hash)
		}
		DataType::UINT64 if fits(8) => {
			values(&words::<8>(raw), |w| u64::from_le_bytes(*w).to_string(), hash)
		}
		DataType::FLOAT16 | DataType::BFLOAT16 if fits(2) => {
			values(&words::<2>(raw), |w| format!("0x{:04x}", u16::from_le_bytes(*w)), hash)
		}
		_ => values(raw, |b| format!("0x{b:02x}"), hash),
	}
}

/// 64-bit FNV-1a, a small deterministic hash for summaries of long tensor data.
struct Fnv(u64);

impl Fnv {
	fn new() -> Self {
		Fnv(0xcbf2_9ce4_8422_2325)
	}

	fn write(&mut self, bytes: &[u8]) {
		for &byte in bytes {
			self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
		}
	}

	fn finish(&self) -> u64 {
		self.0
	}
}
