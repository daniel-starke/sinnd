//! Golden tests of the ONNX codec: `codec/reference.onnx` (written by the official onnx package
//! with `codec/reference.py`) decodes, re-encodes to identical bytes and dumps as
//! `codec/reference.dump`; a model built here that sets every modeled field round-trips and dumps
//! as `codec/all_fields.dump`. `SINND_BLESS=1` rewrites the dumps.

use sinnd_onnx::onnx::*;
use sinnd_onnx::protobuf::{Decode, Encode};
use std::path::{Path, PathBuf};

fn directory() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("codec")
}

fn check_golden(file: &str, actual: &str) {
	let path = directory().join(file);
	if std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1") {
		std::fs::write(&path, actual).unwrap();
		return;
	}
	let expected = std::fs::read_to_string(&path).unwrap_or_default().replace("\r\n", "\n");
	assert!(
		actual == expected,
		"golden mismatch (SINND_BLESS=1 rewrites) {}:\n{actual}",
		path.display()
	);
}

#[test]
fn reference_model_round_trips_to_identical_bytes() {
	let bytes = std::fs::read(directory().join("reference.onnx")).unwrap();
	let model = decode_model(&bytes).unwrap();
	assert_eq!(model.ir_version, 11);
	let graph = model.graph.as_ref().unwrap();
	assert_eq!(graph.node.len(), 6);
	assert_eq!(graph.node[3].input, ["h#2", "w2", ""]);
	let external = &graph.initializer[3];
	assert_eq!(external.data_location, DataLocation::EXTERNAL);
	assert_eq!(external.external_data.len(), 3);
	assert!(encode_model(&model) == bytes, "re-encoded bytes differ from the reference writer");
	check_golden("reference.dump", &dump_model(&model));
}

fn entry(key: &str, value: &str) -> StringStringEntryProto {
	StringStringEntryProto { key: key.to_owned(), value: value.to_owned() }
}

fn every_field_tensor() -> TensorProto {
	TensorProto {
		dims: vec![2, 3],
		data_type: DataType::FLOAT,
		segment: Some(TensorSegment { begin: 1, end: 7 }),
		float_data: vec![1.0, -0.0, f32::INFINITY],
		int32_data: vec![-1, 7],
		string_data: vec![b"a\"b".to_vec(), vec![0xff, b'x']],
		int64_data: vec![i64::MIN, i64::MAX],
		name: "weird name".to_owned(),
		raw_data: (0..40u8).collect(),
		double_data: vec![0.1, 1e300],
		uint64_data: vec![u64::MAX],
		doc_string: "every field".to_owned(),
		external_data: vec![entry("location", "x.bin")],
		data_location: DataLocation(7),
		metadata_props: vec![entry("k", "v")],
	}
}

fn every_field_model() -> ModelProto {
	let nested = |inner: TypeProto| Some(Box::new(inner));
	let scalar = || TypeProto::tensor(DataType::INT64, Some(TensorShapeProto::default()));
	let sparse = SparseTensorProto {
		values: Some(TensorProto {
			dims: vec![2],
			data_type: DataType::DOUBLE,
			double_data: vec![1.5, 2.5],
			..TensorProto::default()
		}),
		indices: Some(TensorProto {
			dims: vec![2],
			data_type: DataType::INT64,
			int64_data: vec![0, 3],
			..TensorProto::default()
		}),
		dims: vec![4],
	};
	let body = GraphProto {
		name: "body".to_owned(),
		output: vec![ValueInfoProto::tensor("z", DataType::FLOAT, None)],
		node: vec![NodeProto {
			output: vec!["z".to_owned()],
			op_type: "Constant".to_owned(),
			attribute: vec![AttributeProto::float("value_float", 2.5)],
			..NodeProto::default()
		}],
		..GraphProto::default()
	};
	let attributes = vec![
		AttributeProto::float("f", -0.0),
		AttributeProto::int("i", -3),
		AttributeProto::string("s", "text\n"),
		AttributeProto::tensor("t", every_field_tensor()),
		AttributeProto::graph("g", body.clone()),
		AttributeProto::floats("floats", vec![0.5, f32::NAN]),
		AttributeProto::ints("ints", vec![-1, 0, 1]),
		AttributeProto::strings("strings", &["a", ""]),
		AttributeProto {
			tensors: vec![TensorProto {
				data_type: DataType::BOOL,
				raw_data: vec![1, 0],
				dims: vec![2],
				..TensorProto::default()
			}],
			..AttributeProto::default()
		},
		AttributeProto {
			name: "graphs".to_owned(),
			r#type: AttributeType::GRAPHS,
			graphs: vec![body.clone(), GraphProto::default()],
			doc_string: "two bodies".to_owned(),
			..AttributeProto::default()
		},
		AttributeProto {
			name: "sparse".to_owned(),
			r#type: AttributeType::SPARSE_TENSOR,
			sparse_tensor: Some(sparse.clone()),
			..AttributeProto::default()
		},
		AttributeProto {
			name: "sparses".to_owned(),
			r#type: AttributeType::SPARSE_TENSORS,
			sparse_tensors: vec![sparse.clone()],
			..AttributeProto::default()
		},
		AttributeProto {
			name: "tp".to_owned(),
			r#type: AttributeType::TYPE_PROTO,
			tp: Some(scalar()),
			..AttributeProto::default()
		},
		AttributeProto {
			name: "tps".to_owned(),
			r#type: AttributeType::TYPE_PROTOS,
			type_protos: vec![scalar(), TypeProto::default()],
			..AttributeProto::default()
		},
		AttributeProto::reference("alpha", AttributeType::FLOAT, "scale"),
		AttributeProto {
			name: "future".to_owned(),
			r#type: AttributeType(99),
			..AttributeProto::default()
		},
	];
	let shape = TensorShapeProto::new(vec![
		Dimension::value(0),
		Dimension::param("N"),
		Dimension::unknown(),
		Dimension {
			value: Some(DimensionValue::Param("odd name".to_owned())),
			denotation: "DATA_BATCH".to_owned(),
		},
	]);
	let types = vec![
		ValueInfoProto {
			name: "a".to_owned(),
			r#type: Some(TypeProto {
				denotation: "TENSOR".to_owned(),
				..TypeProto::tensor(DataType(99), Some(shape))
			}),
			doc_string: "input a".to_owned(),
			metadata_props: vec![entry("sinnd.dtype", "float32")],
		},
		ValueInfoProto {
			name: "seq".to_owned(),
			r#type: Some(TypeProto {
				value: Some(TypeValue::Sequence(SequenceTypeProto { elem_type: nested(scalar()) })),
				denotation: String::new(),
			}),
			..ValueInfoProto::default()
		},
		ValueInfoProto {
			name: "map".to_owned(),
			r#type: Some(TypeProto {
				value: Some(TypeValue::Map(MapTypeProto {
					key_type: DataType::STRING,
					value_type: nested(scalar()),
				})),
				denotation: "MAP".to_owned(),
			}),
			..ValueInfoProto::default()
		},
		ValueInfoProto {
			name: "sparse".to_owned(),
			r#type: Some(TypeProto {
				value: Some(TypeValue::SparseTensor(TensorTypeProto {
					elem_type: DataType::FLOAT16,
					shape: None,
				})),
				denotation: "SPARSE".to_owned(),
			}),
			..ValueInfoProto::default()
		},
		ValueInfoProto {
			name: "opt".to_owned(),
			r#type: Some(TypeProto {
				value: Some(TypeValue::Optional(OptionalTypeProto { elem_type: None })),
				denotation: String::new(),
			}),
			..ValueInfoProto::default()
		},
		ValueInfoProto { name: "untyped".to_owned(), ..ValueInfoProto::default() },
	];
	let raw_tensors = [
		(DataType::INT8, vec![0xff, 1]),
		(DataType::UINT16, vec![1, 2]),
		(DataType::INT32, vec![0xff, 0xff, 0xff, 0xff]),
		(DataType::UINT32, vec![1, 0, 0, 0]),
		(DataType::INT64, (0..8).collect()),
		(DataType::UINT64, vec![0xff; 8]),
		(DataType::DOUBLE, 1.5f64.to_le_bytes().to_vec()),
		(DataType::FLOAT16, vec![0x00, 0x3c]),
		(DataType::FLOAT, vec![1, 2, 3]),
		(DataType::INT4, vec![0x12]),
		(DataType::FLOAT, (0..80).flat_map(|i: i32| (i as f32).to_le_bytes()).collect()),
	];
	let initializer = raw_tensors
		.into_iter()
		.enumerate()
		.map(|(index, (data_type, raw_data))| TensorProto {
			name: format!("raw{index}"),
			data_type,
			raw_data,
			..TensorProto::default()
		})
		.chain([
			every_field_tensor(),
			TensorProto { name: "empty".to_owned(), ..TensorProto::default() },
		])
		.collect();
	let graph = GraphProto {
		node: vec![
			NodeProto {
				input: vec!["a".to_owned(), String::new()],
				output: vec!["b".to_owned(), "c".to_owned()],
				name: "Model/node".to_owned(),
				op_type: "Everything".to_owned(),
				attribute: attributes,
				doc_string: "all attribute kinds".to_owned(),
				domain: "com.example".to_owned(),
				overload: "v2".to_owned(),
				metadata_props: vec![entry("sinnd.label", "every")],
			},
			NodeProto {
				op_type: "Sink".to_owned(),
				input: vec!["b".to_owned()],
				..NodeProto::default()
			},
		],
		name: "Model".to_owned(),
		initializer,
		doc_string: "graph doc".to_owned(),
		input: types.clone(),
		output: vec![ValueInfoProto::tensor(
			"b",
			DataType::FLOAT,
			Some(TensorShapeProto::default()),
		)],
		value_info: types,
		sparse_initializer: vec![sparse],
		metadata_props: vec![entry("g", "1")],
	};
	let function = FunctionProto {
		name: "Block".to_owned(),
		input: vec!["x".to_owned()],
		output: vec!["y".to_owned()],
		attribute: vec!["heads".to_owned()],
		node: vec![NodeProto {
			input: vec!["x".to_owned()],
			output: vec!["y".to_owned()],
			op_type: "LeakyRelu".to_owned(),
			attribute: vec![AttributeProto::reference("alpha", AttributeType::FLOAT, "scale")],
			..NodeProto::default()
		}],
		doc_string: "function doc".to_owned(),
		opset_import: vec![OperatorSetIdProto { domain: String::new(), version: 23 }],
		domain: "sinnd.local".to_owned(),
		attribute_proto: vec![
			AttributeProto::float("scale", 0.01),
			AttributeProto::graph("g", body),
		],
		value_info: vec![ValueInfoProto::tensor("y", DataType::FLOAT, None)],
		overload: "o".to_owned(),
		metadata_props: vec![entry("f", "2")],
	};
	ModelProto {
		ir_version: DEFAULT_IR_VERSION,
		producer_name: "sinnd-onnx".to_owned(),
		producer_version: "1.0.0".to_owned(),
		domain: "org.example".to_owned(),
		model_version: 3,
		doc_string: "model doc \"quoted\"".to_owned(),
		graph: Some(graph),
		opset_import: vec![
			OperatorSetIdProto { domain: String::new(), version: DEFAULT_OPSET },
			OperatorSetIdProto { domain: "sinnd.local".to_owned(), version: 1 },
		],
		metadata_props: vec![entry("source", "codec.rs")],
		functions: vec![function, FunctionProto::default()],
	}
}

#[test]
fn every_field_round_trips() {
	let model = every_field_model();
	let bytes = encode_model(&model);
	assert_eq!(bytes.len(), model.encoded_len());
	let decoded = decode_model(&bytes).unwrap();
	// NaN in `floats` defeats `PartialEq`; the encodings compare bit for bit
	assert!(encode_model(&decoded) == bytes);
	let mut without_nan = model.clone();
	let mut decoded_without_nan = decoded;
	for model in [&mut without_nan, &mut decoded_without_nan] {
		let node = &mut model.graph.as_mut().unwrap().node[0];
		node.attribute[5].floats.clear();
	}
	assert_eq!(decoded_without_nan, without_nan);
	check_golden("all_fields.dump", &dump_model(&model));
}

#[test]
fn decoding_reports_offsets() {
	let mut bytes = encode_model(&every_field_model());
	// the last 3 bytes are the empty second function; 4 cut into the first one
	bytes.truncate(bytes.len() - 4);
	let error = ModelProto::decode(&bytes).unwrap_err();
	assert!(error.to_string().starts_with("invalid protobuf data at byte "), "{error}");
}
