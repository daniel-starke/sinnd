//! Random tests of the ONNX codec: generated models round-trip through the wire format, and
//! mutated encodings never panic the reader or the dump.

use super::*;
use crate::protobuf::{Decode, Encode};

struct Lcg(u64);

impl Lcg {
	fn below(&mut self, bound: u64) -> u64 {
		self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
		(self.0 >> 33).checked_rem(bound).unwrap_or(0)
	}

	fn chance(&mut self, one_in: u64) -> bool {
		self.below(one_in) == 0
	}

	fn count(&mut self, max: u64) -> usize {
		self.below(max + 1) as usize
	}

	fn int(&mut self) -> i64 {
		match self.below(4) {
			0 => 0,
			1 => self.below(300) as i64 - 150,
			2 => i64::MIN,
			_ => (self.below(u64::MAX) << 31) as i64,
		}
	}

	fn text(&mut self) -> String {
		const PIECES: [&str; 8] = ["x", "Model/x#2", "", "fc.weight", "ä", "√", "\"", "a b"];
		(0..self.count(3)).map(|_| PIECES[self.below(8) as usize]).collect()
	}

	fn bytes(&mut self) -> Vec<u8> {
		(0..self.count(12)).map(|_| self.below(256) as u8).collect()
	}

	fn float(&mut self) -> f32 {
		match self.below(4) {
			0 => 0.0,
			1 => -0.0,
			2 => self.below(1000) as f32 / 8.0,
			_ => f32::INFINITY,
		}
	}
}

fn entries(random: &mut Lcg) -> Vec<StringStringEntryProto> {
	(0..random.count(2))
		.map(|_| StringStringEntryProto { key: random.text(), value: random.text() })
		.collect()
}

fn tensor(random: &mut Lcg) -> TensorProto {
	TensorProto {
		dims: (0..random.count(3)).map(|_| random.int()).collect(),
		data_type: DataType(random.below(26) as i32),
		segment: random.chance(4).then(|| TensorSegment { begin: random.int(), end: random.int() }),
		float_data: (0..random.count(3)).map(|_| random.float()).collect(),
		int32_data: (0..random.count(3)).map(|_| random.int() as i32).collect(),
		string_data: (0..random.count(2)).map(|_| random.bytes()).collect(),
		int64_data: (0..random.count(3)).map(|_| random.int()).collect(),
		name: random.text(),
		raw_data: random.bytes(),
		double_data: (0..random.count(2)).map(|_| f64::from(random.float())).collect(),
		uint64_data: (0..random.count(2)).map(|_| random.int() as u64).collect(),
		doc_string: random.text(),
		external_data: entries(random),
		data_location: DataLocation(random.below(3) as i32),
		metadata_props: entries(random),
	}
}

fn type_proto(random: &mut Lcg, depth: u32) -> TypeProto {
	let shape = |random: &mut Lcg| {
		(!random.chance(3)).then(|| TensorShapeProto {
			dim: (0..random.count(3))
				.map(|_| Dimension {
					value: match random.below(3) {
						0 => None,
						1 => Some(DimensionValue::Value(random.int())),
						_ => Some(DimensionValue::Param(random.text())),
					},
					denotation: if random.chance(4) { random.text() } else { String::new() },
				})
				.collect(),
		})
	};
	let nested = |random: &mut Lcg| {
		(depth < 3 && random.chance(2)).then(|| Box::new(type_proto(random, depth + 1)))
	};
	let value = match random.below(6) {
		0 => None,
		1 | 2 => Some(TypeValue::Tensor(TensorTypeProto {
			elem_type: DataType(random.below(26) as i32),
			shape: shape(random),
		})),
		3 => Some(TypeValue::Sequence(SequenceTypeProto { elem_type: nested(random) })),
		4 => Some(TypeValue::Map(MapTypeProto {
			key_type: DataType(random.below(26) as i32),
			value_type: nested(random),
		})),
		_ if random.chance(2) => {
			Some(TypeValue::Optional(OptionalTypeProto { elem_type: nested(random) }))
		}
		_ => Some(TypeValue::SparseTensor(TensorTypeProto {
			elem_type: DataType(random.below(26) as i32),
			shape: shape(random),
		})),
	};
	TypeProto { value, denotation: if random.chance(4) { random.text() } else { String::new() } }
}

fn value_info(random: &mut Lcg) -> ValueInfoProto {
	ValueInfoProto {
		name: random.text(),
		r#type: (!random.chance(5)).then(|| type_proto(random, 0)),
		doc_string: random.text(),
		metadata_props: entries(random),
	}
}

fn attribute(random: &mut Lcg, depth: u32) -> AttributeProto {
	let mut attribute = AttributeProto {
		name: random.text(),
		r#type: AttributeType(random.below(16) as i32),
		doc_string: if random.chance(4) { random.text() } else { String::new() },
		ref_attr_name: if random.chance(6) { random.text() } else { String::new() },
		..AttributeProto::default()
	};
	match random.below(10) {
		0 => attribute.f = random.float(),
		1 => attribute.i = random.int(),
		2 => attribute.s = random.bytes(),
		3 => attribute.t = Some(tensor(random)),
		4 if depth < 2 => attribute.g = Some(Box::new(graph(random, depth + 1))),
		5 => attribute.floats = (0..random.count(3)).map(|_| random.float()).collect(),
		6 => attribute.ints = (0..random.count(3)).map(|_| random.int()).collect(),
		7 => attribute.strings = (0..random.count(3)).map(|_| random.bytes()).collect(),
		8 => attribute.tp = Some(type_proto(random, 0)),
		_ => {
			attribute.sparse_tensor = Some(SparseTensorProto {
				values: Some(tensor(random)),
				indices: random.chance(2).then(|| tensor(random)),
				dims: vec![random.int()],
			})
		}
	}
	attribute
}

fn node(random: &mut Lcg, depth: u32) -> NodeProto {
	NodeProto {
		input: (0..random.count(3)).map(|_| random.text()).collect(),
		output: (0..random.count(2)).map(|_| random.text()).collect(),
		name: random.text(),
		op_type: random.text(),
		attribute: (0..random.count(3)).map(|_| attribute(random, depth)).collect(),
		doc_string: random.text(),
		domain: random.text(),
		overload: if random.chance(5) { random.text() } else { String::new() },
		metadata_props: entries(random),
	}
}

fn graph(random: &mut Lcg, depth: u32) -> GraphProto {
	GraphProto {
		node: (0..random.count(4)).map(|_| node(random, depth)).collect(),
		name: random.text(),
		initializer: (0..random.count(2)).map(|_| tensor(random)).collect(),
		doc_string: random.text(),
		input: (0..random.count(3)).map(|_| value_info(random)).collect(),
		output: (0..random.count(2)).map(|_| value_info(random)).collect(),
		value_info: (0..random.count(2)).map(|_| value_info(random)).collect(),
		sparse_initializer: Vec::new(),
		metadata_props: entries(random),
	}
}

fn opsets(random: &mut Lcg) -> Vec<OperatorSetIdProto> {
	(0..random.count(2))
		.map(|_| OperatorSetIdProto { domain: random.text(), version: random.int() })
		.collect()
}

fn model(random: &mut Lcg) -> ModelProto {
	ModelProto {
		ir_version: random.int(),
		producer_name: random.text(),
		producer_version: random.text(),
		domain: random.text(),
		model_version: random.int(),
		doc_string: random.text(),
		graph: (!random.chance(6)).then(|| graph(random, 0)),
		opset_import: opsets(random),
		metadata_props: entries(random),
		functions: (0..random.count(1))
			.map(|_| FunctionProto {
				name: random.text(),
				input: vec![random.text()],
				output: vec![random.text()],
				attribute: vec![random.text()],
				node: (0..random.count(2)).map(|_| node(random, 1)).collect(),
				doc_string: random.text(),
				opset_import: opsets(random),
				domain: random.text(),
				attribute_proto: (0..random.count(2)).map(|_| attribute(random, 1)).collect(),
				value_info: vec![value_info(random)],
				overload: random.text(),
				metadata_props: entries(random),
			})
			.collect(),
	}
}

fn iterations(default: u64) -> u64 {
	std::env::var("RANDOM_ITERATIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

#[test]
fn random_models_round_trip() {
	let mut random = Lcg(0x0_44E7);
	for iteration in 0..iterations(2_000) {
		let original = model(&mut random);
		let bytes = original.encode_to_vec();
		assert_eq!(bytes.len(), original.encoded_len(), "iteration {iteration}");
		let decoded = ModelProto::decode(&bytes).unwrap();
		// the generator makes no NaN, so the structures compare directly
		assert_eq!(decoded, original, "iteration {iteration}");
		let _ = dump_model(&decoded);
	}
}

#[test]
fn random_mutated_models_never_panic() {
	let mut random = Lcg(0xBAD_F00D);
	for _ in 0..iterations(5_000) {
		let mut bytes = model(&mut random).encode_to_vec();
		for _ in 0..=random.below(4) {
			let length = bytes.len() as u64;
			match random.below(4) {
				0 => bytes.truncate(random.below(length + 1) as usize),
				1 if length > 0 => bytes[random.below(length) as usize] ^= 1 << random.below(8),
				2 if length > 0 => bytes[random.below(length) as usize] = random.below(256) as u8,
				_ => bytes.insert(random.below(length + 1) as usize, random.below(256) as u8),
			}
		}
		if let Ok(decoded) = ModelProto::decode(&bytes) {
			let _ = dump_model(&decoded);
			let encoded = decoded.encode_to_vec();
			let again = ModelProto::decode(&encoded).unwrap().encode_to_vec();
			assert!(again == encoded, "re-encoding is not stable");
		}
	}
}
