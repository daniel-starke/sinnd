//! The export never panics on input (AGENTS.md, hard rules): every model of the `.sinnd` test
//! inputs of the workspace that elaborates is exported with several option sets; errors are fine,
//! panics are not. `RANDOM_ITERATIONS` sets the number of option sets per model, up to
//! [`MAX_VARIANTS`]: the options are a small finite space, so more runs test nothing new.

use sinnd::diag::Diagnostics;
use sinnd::elaborate::elaborate;
use sinnd::modules::{LoadError, SourceLoader, load_program};
use sinnd::semantics::check_program;
use sinnd::shapes::check_shapes;
use sinnd::source::SourceMap;
use sinnd_onnx::export::{DimNames, ExportOptions, MAX_OPSET, MIN_OPSET, Weights, export};
use sinnd_onnx::onnx::DataType;
use sinnd_testing::{for_each_case, random_iterations};
use std::path::{Path, PathBuf};

/// Loads imports relative to the directory of the root file.
struct DirectoryLoader {
	directory: PathBuf,
}

impl SourceLoader for DirectoryLoader {
	fn load(&mut self, path: &str) -> Result<Vec<u8>, LoadError> {
		std::fs::read(self.directory.join(path)).map_err(|_| LoadError::NotFound)
	}
}

fn collect(directory: &Path, out: &mut Vec<PathBuf>) {
	let Ok(entries) = std::fs::read_dir(directory) else { return };
	for entry in entries.flatten() {
		let path = entry.path();
		if path.is_dir() {
			collect(&path, out);
		} else if path.extension().is_some_and(|e| e == "sinnd") {
			out.push(path);
		}
	}
}

/// Options from a number: every combination of the switches over the iterations.
fn options(variant: u64) -> ExportOptions {
	let opsets = (MAX_OPSET - MIN_OPSET + 1) as u64;
	ExportOptions {
		opset: MIN_OPSET + (variant % opsets) as i64,
		weights: match variant / opsets % 3 {
			0 => Weights::Inputs,
			1 => Weights::Zeros,
			_ => Weights::Random,
		},
		seed: variant,
		dtypes: Vec::new(),
		real_type: [DataType::FLOAT, DataType::FLOAT16, DataType::DOUBLE][(variant % 3) as usize],
		functions: variant % 2 == 1,
		custom_ops: !variant.is_multiple_of(5),
		drop_dropout: variant.is_multiple_of(7),
		dim_names: if variant.is_multiple_of(4) { DimNames::Generated } else { DimNames::Unnamed },
		external_data: (variant % 3 == 2).then(|| "m.onnx.data".to_owned()),
	}
}

/// Most option sets per model.
const MAX_VARIANTS: u64 = 64;

fn iterations() -> u64 {
	let given = std::env::var("RANDOM_ITERATIONS").ok().and_then(|v| v.parse().ok());
	given.unwrap_or(4).min(MAX_VARIANTS)
}

#[test]
fn random_exports_of_test_inputs_do_not_panic() {
	let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
	let mut files = Vec::new();
	collect(&crates, &mut files);
	files.sort();
	let doc = crates.join("..").join("doc");
	let mut exported = 0;
	for file in files {
		if file.starts_with(&doc) {
			continue;
		}
		let Ok(bytes) = std::fs::read(&file) else { continue };
		let directory = file.parent().map(Path::to_path_buf).unwrap_or_default();
		let name = file.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let mut loader = DirectoryLoader { directory };
		let program = load_program(&name, bytes, &mut loader, &mut map, &mut diagnostics);
		if diagnostics.has_errors() {
			continue;
		}
		let semantics = check_program(&program, &mut diagnostics);
		if diagnostics.has_errors() {
			continue;
		}
		check_shapes(&program, &semantics, &mut diagnostics);
		if diagnostics.has_errors() {
			continue;
		}
		let models: Vec<_> = program
			.definition_ids()
			.filter(|&id| id.module == program.root())
			.filter(|&id| {
				program.definition(id).is_some_and(|d| d.kind == sinnd::ast::DefinitionKind::Model)
			})
			.collect();
		for model in models {
			let mut diagnostics = Diagnostics::new();
			let Some(graph) = elaborate(&program, &semantics, model, &[], &mut diagnostics) else {
				continue;
			};
			// large spec models only with graph inputs, so the test stays fast
			let small = graph.nodes.len() < 2000;
			for variant in 0..iterations() {
				let mut options = options(variant.wrapping_mul(2654435761) % 1000);
				if !small {
					options.weights = Weights::Inputs;
				}
				// every export adds the decomposition sources to its map
				let mut map = map.clone();
				let mut diagnostics = Diagnostics::new();
				let _ = export(&program, &semantics, &graph, &mut map, &options, &mut diagnostics);
				exported += 1;
			}
		}
	}
	assert!(exported > 50, "only {exported} exports");
}

/// Exported models of the test inputs (small ones, default options).
fn exported_models() -> Vec<Vec<u8>> {
	let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests").join("export");
	let mut files = Vec::new();
	collect(&directory, &mut files);
	files.sort();
	let mut models = Vec::new();
	for file in files {
		let Ok(bytes) = std::fs::read(&file) else { continue };
		let mut map = SourceMap::new();
		let mut diagnostics = Diagnostics::new();
		let mut loader = DirectoryLoader { directory: directory.clone() };
		let program = load_program("t.sinnd", bytes, &mut loader, &mut map, &mut diagnostics);
		let semantics = check_program(&program, &mut diagnostics);
		check_shapes(&program, &semantics, &mut diagnostics);
		if diagnostics.has_errors() {
			continue;
		}
		for model in program.definition_ids().filter(|&id| id.module == program.root()) {
			if !program
				.definition(model)
				.is_some_and(|d| d.kind == sinnd::ast::DefinitionKind::Model)
			{
				continue;
			}
			let Some(graph) = elaborate(&program, &semantics, model, &[], &mut diagnostics) else {
				continue;
			};
			let options = ExportOptions::default();
			if let Some(onnx) =
				export(&program, &semantics, &graph, &mut map, &options, &mut diagnostics)
					.map(|exported| exported.model)
			{
				models.push(sinnd_onnx::onnx::encode_model(&onnx));
			}
		}
	}
	models
}

fn import_quietly(bytes: &[u8], raise: bool) {
	let mut map = SourceMap::new();
	let mut diagnostics = Diagnostics::new();
	let options = sinnd_onnx::import::ImportOptions { raise };
	let _ = sinnd_onnx::import_model("m.onnx", bytes, &options, &mut map, &mut diagnostics);
}

/// The import never panics (AGENTS.md, hard rules): exported models with random bytes changed or
/// cut off, and with random structural changes (operators, inputs, attributes swapped between
/// nodes), import with errors or without, never with a panic. `RANDOM_ITERATIONS` is the number
/// of mutated models (cases), each imported twice; the cases cycle through the models.
#[test]
fn random_imports_do_not_panic() {
	let models = exported_models();
	assert!(models.len() > 10, "only {} models", models.len());
	let cases = random_iterations(4 * models.len() as u64);
	for_each_case(0x5eed, cases, |case, random| {
		let bytes = &models[(case % models.len() as u64) as usize];
		let round = case / models.len() as u64;
		// bytes
		let mut changed = bytes.clone();
		for _ in 0..1 + random.index(4) {
			let at = random.index(changed.len());
			if let Some(byte) = changed.get_mut(at) {
				*byte = random.byte();
			}
		}
		if random.index(4) == 0 {
			changed.truncate(random.index(changed.len()));
		}
		import_quietly(&changed, round % 2 == 1);
		// structure
		let Ok(mut model) = sinnd_onnx::onnx::decode_model(bytes) else { return };
		let Some(graph) = model.graph.as_mut() else { return };
		let count = graph.node.len();
		for _ in 0..1 + random.index(3) {
			let (a, b) = (random.index(count), random.index(count));
			match random.index(5) {
				0 => {
					if let (Some(op), Some(node)) =
						(graph.node.get(a).map(|n| n.op_type.clone()), graph.node.get_mut(b))
					{
						node.op_type = op;
					}
				}
				1 => {
					if let Some(node) = graph.node.get_mut(a)
						&& !node.input.is_empty()
					{
						let at = random.index(node.input.len());
						node.input.remove(at);
					}
				}
				2 => {
					if let (Some(attrs), Some(node)) =
						(graph.node.get(a).map(|n| n.attribute.clone()), graph.node.get_mut(b))
					{
						node.attribute = attrs;
					}
				}
				3 => {
					let name = graph
						.node
						.get(a)
						.and_then(|n| n.output.first().cloned())
						.unwrap_or_default();
					if let Some(node) = graph.node.get_mut(b)
						&& let Some(input) = node.input.first_mut()
					{
						*input = name;
					}
				}
				_ => {
					if a < count {
						graph.node.swap(a, b);
					}
				}
			}
		}
		import_quietly(&sinnd_onnx::onnx::encode_model(&model), round.is_multiple_of(2));
	});
}

/// A safetensors file with a few tensors.
fn safetensors_file() -> Vec<u8> {
	let header = concat!(
		r#"{"__metadata__":{"format":"pt"},"#,
		r#""w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"#,
		r#""b\u00e9":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]},"#,
		r#""s":{"dtype":"I64","shape":[],"data_offsets":[20,28]}}"#
	);
	let mut file = (header.len() as u64).to_le_bytes().to_vec();
	file.extend_from_slice(header.as_bytes());
	file.extend(std::iter::repeat_n(1u8, 28));
	file
}

/// Reading checkpoints and comparing models never panics (AGENTS.md, hard rules): safetensors
/// files and exported models with random bytes changed or cut off are read as checkpoints, and
/// the changed models are compared with the originals (interop §3.4, §5.4). `RANDOM_ITERATIONS`
/// is the number of changed files (cases), cycling through the inputs.
#[test]
fn random_checkpoints_do_not_panic() {
	use sinnd_onnx::checkpoint::{CheckpointFormat, read_checkpoint};
	let models = exported_models();
	let safetensors = safetensors_file();
	assert!(read_checkpoint("c", CheckpointFormat::Safetensors, &safetensors).is_ok());
	let inputs: Vec<(CheckpointFormat, &Vec<u8>)> = models
		.iter()
		.map(|bytes| (CheckpointFormat::Onnx, bytes))
		.chain([(CheckpointFormat::Safetensors, &safetensors)])
		.collect();
	let cases = random_iterations(4 * inputs.len() as u64);
	for_each_case(0xc0ffee, cases, |case, random| {
		let (format, bytes) = inputs[(case % inputs.len() as u64) as usize];
		let mut changed = bytes.clone();
		for _ in 0..1 + random.index(4) {
			let at = random.index(changed.len());
			if let Some(byte) = changed.get_mut(at) {
				*byte = random.byte();
			}
		}
		if random.index(4) == 0 {
			changed.truncate(random.index(changed.len()));
		}
		let _ = read_checkpoint("c", format, &changed);
		if format == CheckpointFormat::Onnx
			&& let (Ok(original), Ok(mutated)) =
				(sinnd_onnx::onnx::decode_model(bytes), sinnd_onnx::onnx::decode_model(&changed))
		{
			let _ = sinnd_onnx::compare::structural_differences(&original, &mutated);
		}
	});
}
