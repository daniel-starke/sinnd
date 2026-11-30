//! Checkpoint files of `--weights <file>` (interop §3.4): the random weights of an export, read
//! back from the exported ONNX model and from a safetensors file with the same tensors, give the
//! same initializers; unusable and mismatching tensors are errors.

use sinnd::modules::{MemoryLoader, SourceLoader};
use sinnd_cli::IoError;
use sinnd_onnx::onnx::{DataType, TensorProto, decode_model};
use sinnd_onnx::{Host, run};
use std::collections::BTreeMap;

/// Files in memory.
struct MemoryHost {
	files: BTreeMap<String, Vec<u8>>,
	loader: MemoryLoader,
}

impl Host for MemoryHost {
	fn read(&mut self, path: &str) -> Result<Vec<u8>, IoError> {
		self.files.get(path).cloned().ok_or_else(|| IoError {
			path: path.to_owned(),
			writing: false,
			error: std::io::Error::new(std::io::ErrorKind::NotFound, "file not found"),
		})
	}

	fn write(&mut self, path: &str, data: &[u8]) -> Result<(), IoError> {
		self.files.insert(path.to_owned(), data.to_vec());
		Ok(())
	}

	fn loader(&mut self) -> &mut dyn SourceLoader {
		&mut self.loader
	}
}

const MODEL: &str = "import std.nn

model Tagger(@dtype(:int64) tokens: [N, T]; vocab: int = 16, dim: int = 4) -> (logits: [N, T, vocab]) {
    x = Embedding(tokens, num=vocab, dim=dim)
    x = LayerNorm(x)
    logits = Linear(x, out=vocab)
}
";

fn host() -> MemoryHost {
	let files = BTreeMap::from([("m.sinnd".to_owned(), MODEL.as_bytes().to_vec())]);
	MemoryHost { files, loader: MemoryLoader::new() }
}

/// Exports `m.sinnd` with `args` to `out.onnx`; returns the exit code and stderr.
fn export(host: &mut MemoryHost, args: &[&str]) -> (u8, String) {
	let mut all = vec!["m.sinnd".to_owned(), "-o".to_owned(), "out.onnx".to_owned()];
	all.extend(args.iter().map(|arg| (*arg).to_owned()));
	let outcome = run(all, host);
	(outcome.exit.code(), outcome.stderr)
}

/// The initializers of `out.onnx` as (name, dims, element type, little-endian data).
fn initializers(host: &MemoryHost) -> Vec<(String, Vec<i64>, DataType, Vec<u8>)> {
	let model = decode_model(&host.files["out.onnx"]).expect("a model");
	let graph = model.graph.expect("a graph");
	graph
		.initializer
		.iter()
		.map(|t: &TensorProto| (t.name.clone(), t.dims.clone(), t.data_type, t.raw_data.clone()))
		.collect()
}

/// A safetensors file of the given tensors with the dtype names of safetensors.
fn safetensors(tensors: &[(&str, &str, &[i64], &[u8])]) -> Vec<u8> {
	let mut header = String::from("{");
	let mut data = Vec::new();
	for (index, (name, dtype, dims, bytes)) in tensors.iter().enumerate() {
		let dims: Vec<String> = dims.iter().map(i64::to_string).collect();
		let separator = if index == 0 { "" } else { "," };
		header.push_str(&format!(
			"{separator}\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
			dims.join(","),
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

/// interop §3.4: random weights read back from ONNX and safetensors give the same initializers
#[test]
fn checkpoints_give_the_weights_back_3_4() {
	let mut host = host();
	assert_eq!(export(&mut host, &["--weights", "random", "--seed", "3"]), (0, String::new()));
	let original = initializers(&host);
	assert_eq!(original.len(), 5, "{original:?}");
	let exported = host.files["out.onnx"].clone();
	host.files.insert("random.onnx".to_owned(), exported);
	assert_eq!(export(&mut host, &["--weights", "random.onnx"]), (0, String::new()));
	assert_eq!(initializers(&host), original);

	let entries: Vec<(&str, &str, &[i64], &[u8])> = original
		.iter()
		.map(|(name, dims, _, data)| (name.as_str(), "F32", dims.as_slice(), data.as_slice()))
		.collect();
	host.files.insert("random.safetensors".to_owned(), safetensors(&entries));
	assert_eq!(export(&mut host, &["--weights", "random.safetensors"]), (0, String::new()));
	assert_eq!(initializers(&host), original);
}

/// interop §3.4: integer data for a float `param` is no conversion; unusable data is an error
#[test]
fn rejects_unusable_checkpoint_tensors_3_4() {
	let mut host = host();
	assert_eq!(export(&mut host, &["--weights", "zeros"]).0, 0);
	let zeros = initializers(&host);
	let mut entries: Vec<(&str, &str, &[i64], &[u8])> = zeros
		.iter()
		.map(|(name, dims, _, data)| (name.as_str(), "F32", dims.as_slice(), data.as_slice()))
		.collect();
	entries[0].1 = "I32";
	host.files.insert("ints.safetensors".to_owned(), safetensors(&entries));
	let (exit, stderr) = export(&mut host, &["--weights", "ints.safetensors"]);
	assert_eq!(exit, 1);
	assert!(
		stderr.contains("error[E0116]") && stderr.contains("`int32`, expected `float`"),
		"{stderr}"
	);
	assert!(stderr.contains("help: only float tensors are converted"), "{stderr}");

	entries[0].1 = "F8_E4M3";
	let count = entries[0].2.iter().product::<i64>() as usize;
	let fp8 = vec![0u8; count];
	entries[0].3 = &fp8;
	host.files.insert("fp8.safetensors".to_owned(), safetensors(&entries));
	let (exit, stderr) = export(&mut host, &["--weights", "fp8.safetensors"]);
	assert_eq!(exit, 1);
	assert!(
		stderr.contains("error[E0115]")
			&& stderr.contains("element type `F8_E4M3` is not supported"),
		"{stderr}"
	);
}
