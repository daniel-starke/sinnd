//! Golden tests of `sinnd-onnx`: every `tests/cli/<case>.args` holds the arguments of one run, one
//! per line, and `<case>.out` the expected exit code, stdout, stderr and written files; an ONNX
//! model shows as its text dump. Files are read relative to `tests/cli`, stdin (`-`) from
//! `<case>.stdin`.
//!
//! Every `tests/diagnostics/<code>.sinnd` is exported (with the arguments of a line `# args: ...`)
//! and must report `<code>`; `<code>.out` holds the rendered diagnostics. Every diagnostic code of
//! the export has such a file. `SINND_BLESS=1` rewrites the golden files.

use sinnd::modules::{LoadError, SourceLoader};
use sinnd_cli::IoError;
use sinnd_onnx::onnx::{self, decode_model, dump_model};
use sinnd_onnx::{Host, run};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn tests_directory(name: &str) -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join(name)
}

struct DirectoryLoader {
	directory: PathBuf,
}

impl SourceLoader for DirectoryLoader {
	fn load(&mut self, path: &str) -> Result<Vec<u8>, LoadError> {
		std::fs::read(self.directory.join(path)).map_err(|_| LoadError::NotFound)
	}
}

/// Reads from a test directory, collects everything written.
struct TestHost {
	loader: DirectoryLoader,
	stdin: Vec<u8>,
	written: BTreeMap<String, Vec<u8>>,
}

impl Host for TestHost {
	fn read(&mut self, path: &str) -> Result<Vec<u8>, IoError> {
		if path == "-" {
			return Ok(std::mem::take(&mut self.stdin));
		}
		std::fs::read(self.loader.directory.join(path)).map_err(|_| IoError {
			path: path.to_owned(),
			writing: false,
			// a fixed message: the text of the OS error differs between platforms
			error: std::io::Error::new(std::io::ErrorKind::NotFound, "file not found"),
		})
	}

	fn write(&mut self, path: &str, data: &[u8]) -> Result<(), IoError> {
		if path.starts_with("readonly/") {
			let error =
				std::io::Error::new(std::io::ErrorKind::PermissionDenied, "permission denied");
			return Err(IoError { path: path.to_owned(), writing: true, error });
		}
		self.written.entry(path.to_owned()).or_default().extend_from_slice(data);
		Ok(())
	}

	fn loader(&mut self) -> &mut dyn SourceLoader {
		&mut self.loader
	}
}

/// The golden form of a written file: the size of an external data file, the dump of an ONNX
/// model, else the text.
fn describe(path: &str, data: &[u8]) -> String {
	if path.ends_with(".data") {
		return format!(
			"{} bytes of external data
",
			data.len()
		);
	}
	match std::str::from_utf8(data) {
		Ok(text) if !text.contains('\0') && !data.is_empty() => text.to_owned(),
		_ => match decode_model(data) {
			Ok(model) => dump_model(&model),
			Err(error) => format!("undecodable data ({} bytes): {error}\n", data.len()),
		},
	}
}

fn run_in(directory: &Path, args: Vec<String>, stdin: Vec<u8>) -> (String, u8, String) {
	let mut host = TestHost {
		loader: DirectoryLoader { directory: directory.to_owned() },
		stdin,
		written: BTreeMap::new(),
	};
	let outcome = run(args, &mut host);
	let mut out = String::new();
	if let Some(stdout) = host.written.remove("-") {
		out.push_str("--- stdout\n");
		out.push_str(&describe("-", &stdout));
	}
	for (path, data) in &host.written {
		// the same golden file on every platform
		let path = path.replace('\\', "/");
		out.push_str(&format!("--- file {path}\n"));
		out.push_str(&describe(&path, data));
	}
	(outcome.stderr, outcome.exit.code(), out)
}

fn inputs(directory: &Path, extension: &str) -> Vec<PathBuf> {
	let mut cases: Vec<PathBuf> = std::fs::read_dir(directory)
		.unwrap()
		.map(|entry| entry.unwrap().path())
		.filter(|path| path.extension().is_some_and(|e| e == extension))
		.collect();
	cases.sort();
	cases
}

fn compare(golden: &Path, actual: &str, failures: &mut Vec<String>) {
	if std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1") {
		std::fs::write(golden, actual).unwrap();
		return;
	}
	let expected = std::fs::read_to_string(golden).unwrap_or_default().replace("\r\n", "\n");
	if actual != expected {
		failures.push(format!("{}:\n--- expected\n{expected}--- got\n{actual}", golden.display()));
	}
}

#[test]
fn golden_runs() {
	let directory = tests_directory("cli");
	let mut failures = Vec::new();
	for case in inputs(&directory, "args") {
		let text = std::fs::read_to_string(&case).unwrap().replace("\r\n", "\n");
		let args = text.lines().filter(|l| !l.is_empty()).map(str::to_owned).collect();
		let stdin = std::fs::read(case.with_extension("stdin")).unwrap_or_default();
		let (stderr, exit, files) = run_in(&directory, args, stdin);
		let actual = format!("exit: {exit}\n--- stderr\n{stderr}{files}");
		compare(&case.with_extension("out"), &actual, &mut failures);
	}
	assert!(
		failures.is_empty(),
		"golden mismatch (SINND_BLESS=1 rewrites):\n{}",
		failures.join("\n")
	);
}

/// Every export code (interop §6) has a golden test.
#[test]
fn export_diagnostics_match_golden_files() {
	let directory = tests_directory("diagnostics");
	let mut failures = Vec::new();
	for input in inputs(&directory, "sinnd") {
		let name = input.file_name().unwrap().to_string_lossy().into_owned();
		let code = name.trim_end_matches(".sinnd").to_owned();
		let text = std::fs::read_to_string(&input).unwrap();
		let mut args = vec![name.clone(), "-o".to_owned(), "out.onnx".to_owned()];
		if let Some(line) = text.lines().find_map(|line| line.strip_prefix("# args:")) {
			args.extend(line.split_whitespace().map(str::to_owned));
		}
		let (stderr, _, _) = run_in(&directory, args, Vec::new());
		assert!(stderr.contains(&format!("[{code}]")), "{name} does not report {code}:\n{stderr}");
		compare(&input.with_extension("out"), &stderr, &mut failures);
	}
	assert!(
		failures.is_empty(),
		"golden mismatch (SINND_BLESS=1 rewrites):\n{}",
		failures.join("\n")
	);
}

/// A tensor value info.
fn tensor_info(name: &str, dims: &[Option<i64>], symbol: &str) -> onnx::ValueInfoProto {
	let dims = dims
		.iter()
		.map(|dim| match dim {
			Some(value) => onnx::Dimension::value(*value),
			None => onnx::Dimension::param(symbol),
		})
		.collect();
	onnx::ValueInfoProto::tensor(
		name,
		onnx::DataType::FLOAT,
		Some(onnx::TensorShapeProto::new(dims)),
	)
}

fn node(op_type: &str, inputs: &[&str], output: &str) -> onnx::NodeProto {
	onnx::NodeProto {
		input: inputs.iter().map(|s| (*s).to_owned()).collect(),
		output: vec![output.to_owned()],
		name: output.to_owned(),
		op_type: op_type.to_owned(),
		..onnx::NodeProto::default()
	}
}

fn model(graph: onnx::GraphProto) -> onnx::ModelProto {
	onnx::ModelProto {
		ir_version: 11,
		producer_name: "fixture".to_owned(),
		graph: Some(graph),
		opset_import: vec![onnx::OperatorSetIdProto { domain: String::new(), version: 23 }],
		..onnx::ModelProto::default()
	}
}

/// `y = Relu(x * W + b)` with initializers, as other tools write it.
fn small_model() -> onnx::ModelProto {
	let weight = onnx::TensorProto {
		dims: vec![4, 3],
		data_type: onnx::DataType::FLOAT,
		name: "fc.weight".to_owned(),
		float_data: vec![0.0; 12],
		..onnx::TensorProto::default()
	};
	let bias = onnx::TensorProto {
		dims: vec![3],
		data_type: onnx::DataType::FLOAT,
		name: "fc.bias".to_owned(),
		float_data: vec![0.0; 3],
		..onnx::TensorProto::default()
	};
	model(onnx::GraphProto {
		node: vec![
			node("MatMul", &["input.1", "fc.weight"], "h"),
			node("Add", &["h", "fc.bias"], "h2"),
			node("Relu", &["h2"], "output"),
		],
		name: "small-net".to_owned(),
		initializer: vec![weight, bias],
		input: vec![tensor_info("input.1", &[None, Some(4)], "batch")],
		output: vec![tensor_info("output", &[None, Some(3)], "batch")],
		..onnx::GraphProto::default()
	})
}

/// A safetensors file of `(name, dtype, shape, data)` entries (interop §3.4).
fn safetensors(entries: &[(&str, &str, &[u64], Vec<u8>)]) -> Vec<u8> {
	let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
	let mut data = Vec::new();
	for (name, dtype, shape, bytes) in entries {
		let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
		header.push_str(&format!(
			",\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
			shape.join(","),
			data.len(),
			data.len() + bytes.len()
		));
		data.extend_from_slice(bytes);
	}
	header.push('}');
	let mut file = (header.len() as u64).to_le_bytes().to_vec();
	file.extend_from_slice(header.as_bytes());
	file.extend_from_slice(&data);
	file
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
	values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A float initializer with typed data.
fn initializer(name: &str, dims: &[i64], values: &[f32]) -> onnx::TensorProto {
	onnx::TensorProto {
		dims: dims.to_vec(),
		data_type: onnx::DataType::FLOAT,
		name: name.to_owned(),
		float_data: values.to_vec(),
		..onnx::TensorProto::default()
	}
}

/// The checkpoints of the golden tests (interop §3.4).
fn checkpoints() -> Vec<(PathBuf, Vec<u8>)> {
	let weight = f32_bytes(&[0.5, -1.0, 2.0, 0.25, 1.5, -3.0]);
	// bfloat16 1.0, 2.0, -0.5 and float16 1.0, 0.5, -2.0
	let bias_bf16 = vec![0x80, 0x3f, 0x00, 0x40, 0x00, 0xbf];
	let half = vec![0x00, 0x3c, 0x00, 0x38, 0x00, 0xc0];
	let cli = safetensors(&[
		("w", "F32", &[2, 3], weight.clone()),
		("bias", "BF16", &[3], bias_bf16),
		("other", "I64", &[], 7i64.to_le_bytes().to_vec()),
	]);
	let diagnostics = safetensors(&[
		("w", "F32", &[2, 3], weight),
		("half", "F16", &[3], half),
		("extra", "F32", &[1], f32_bytes(&[4.0])),
	]);
	let onnx_checkpoint = model(onnx::GraphProto {
		name: "weights".to_owned(),
		initializer: vec![
			initializer("w", &[2, 3], &[0.5, -1.0, 2.0, 0.25, 1.5, -3.0]),
			initializer("bias", &[3], &[1.0, 2.0, -0.5]),
			initializer("s", &[3], &[0.0, 0.1, 0.2]),
		],
		..onnx::GraphProto::default()
	});
	vec![
		(tests_directory("cli").join("checkpoint.safetensors"), cli),
		(tests_directory("cli").join("checkpoint.onnx"), onnx::encode_model(&onnx_checkpoint)),
		(tests_directory("diagnostics").join("checkpoint.safetensors"), diagnostics),
		(tests_directory("diagnostics").join("E0114.safetensors"), b"       [1]".to_vec()),
	]
}

/// The ONNX inputs of the golden tests, built here so they are reproducible.
fn fixtures() -> Vec<(PathBuf, Vec<u8>)> {
	let small = small_model();
	let mut sequence = small.clone();
	if let Some(graph) = sequence.graph.as_mut() {
		let element = onnx::TypeProto::tensor(onnx::DataType::FLOAT, None);
		graph.input[0].r#type = Some(onnx::TypeProto {
			value: Some(onnx::TypeValue::Sequence(onnx::SequenceTypeProto {
				elem_type: Some(Box::new(element)),
			})),
			denotation: String::new(),
		});
	}
	let mut custom = small.clone();
	if let Some(graph) = custom.graph.as_mut() {
		graph.node[2].op_type = "Fancy".to_owned();
		graph.node[2].domain = "com.example".to_owned();
	}
	custom
		.opset_import
		.push(onnx::OperatorSetIdProto { domain: "com.example".to_owned(), version: 1 });
	let mut external = small.clone();
	if let Some(graph) = external.graph.as_mut() {
		let bias = &mut graph.initializer[1];
		bias.float_data.clear();
		bias.data_location = onnx::DataLocation::EXTERNAL;
		bias.external_data = [("location", "missing.data"), ("offset", "0"), ("length", "12")]
			.map(|(key, value)| onnx::StringStringEntryProto {
				key: key.to_owned(),
				value: value.to_owned(),
			})
			.to_vec();
	}
	let mut metadata = small.clone();
	metadata.metadata_props.push(onnx::StringStringEntryProto {
		key: "sinnd.label:Small/@cluster".to_owned(),
		value: "head".to_owned(),
	});
	let cli = tests_directory("cli");
	let diagnostics = tests_directory("diagnostics");
	vec![
		(cli.join("model.onnx"), onnx::encode_model(&small)),
		(diagnostics.join("E0111.onnx"), b"this is no ONNX model\xff\xff".to_vec()),
		(diagnostics.join("E0112.onnx"), onnx::encode_model(&sequence)),
		(diagnostics.join("W0007.onnx"), onnx::encode_model(&custom)),
		(diagnostics.join("W0008.onnx"), onnx::encode_model(&metadata)),
		(diagnostics.join("W0013.onnx"), onnx::encode_model(&external)),
	]
	.into_iter()
	.chain(checkpoints())
	.collect()
}

#[test]
fn fixtures_are_current() {
	let bless = std::env::var_os("SINND_BLESS").is_some_and(|v| v == "1");
	for (path, bytes) in fixtures() {
		if bless {
			std::fs::write(&path, &bytes).unwrap();
			continue;
		}
		let found = std::fs::read(&path).unwrap_or_default();
		assert!(found == bytes, "{} is out of date (SINND_BLESS=1 rewrites)", path.display());
	}
}

/// Every import code (interop §5) has a golden test: `tests/diagnostics/<code>.onnx` is imported.
#[test]
fn import_diagnostics_match_golden_files() {
	let directory = tests_directory("diagnostics");
	let mut failures = Vec::new();
	for input in inputs(&directory, "onnx") {
		let name = input.file_name().unwrap().to_string_lossy().into_owned();
		let code = name.trim_end_matches(".onnx").to_owned();
		let (stderr, _, _) = run_in(
			&directory,
			vec![name.clone(), "-o".to_owned(), "out.sinnd".to_owned()],
			Vec::new(),
		);
		assert!(stderr.contains(&format!("[{code}]")), "{name} does not report {code}:\n{stderr}");
		compare(&input.with_extension("out"), &stderr, &mut failures);
	}
	assert!(
		failures.is_empty(),
		"golden mismatch (SINND_BLESS=1 rewrites):\n{}",
		failures.join("\n")
	);
}
