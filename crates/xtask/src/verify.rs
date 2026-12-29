//! `cargo xtask verify-onnx [<dir>]`: exports the export test models of `sinnd-onnx`
//! (`crates/sinnd-onnx/tests/export`) and the models of the spec examples, each in three variants
//! (default, `--opset 18` with decompositions, `--functions`), into `<dir>` (default
//! `target/verify-onnx`), and checks them with a local Python that has `onnx` and `onnxruntime`:
//! every model must pass `onnx.checker` with `full_check` and run in onnxruntime on random
//! inputs, and the variants of a model must compute the same outputs from the same inputs (the
//! parameters are graph inputs, so they are fed alike). Models with random ops only pass
//! `onnx.checker`: onnxruntime lacks their opset 22 kernels and their outputs differ per run.
//! Models with `MaxRoiPool` or `RoiAlign`, whose opset 22 kernels onnxruntime lacks too, only run at
//! opset 18.
//! Development check only.

use crate::font::workspace_root;
use sinnd::modules::SourceLoader;
use sinnd_cli::{FileSystemLoader, Host, IoError, read_input, write_output};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Checks the models of each line of `sys.argv[1]` (`name<TAB>path<TAB>path...`).
const VERIFY_SCRIPT: &str = r#"
import sys
import numpy as np
import onnx
import onnxruntime as ort

ort.set_default_logger_severity(3)

TYPES = {
    "tensor(float)": np.float32, "tensor(double)": np.float64, "tensor(float16)": np.float16,
    "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(bool)": np.bool_,
}

def feeds_of(session, seed):
    rng = np.random.default_rng(seed)
    feeds = {}
    for value in session.get_inputs():
        # symbolic dims are 4, so exact divisions such as `D / 2` work
        shape = [dim if isinstance(dim, int) else 4 for dim in value.shape]
        dtype = TYPES[value.type]
        if dtype == np.bool_:
            feeds[value.name] = rng.integers(0, 2, size=shape).astype(dtype)
        elif dtype in (np.int64, np.int32):
            # 1 or 2: valid indices into small axes, and never zero, so integer divisors such as
            # those of `Div` and `Mod` do not fail in onnxruntime
            feeds[value.name] = rng.integers(1, 3, size=shape).astype(dtype)
        else:
            feeds[value.name] = rng.standard_normal(shape).astype(dtype)
    return feeds

# onnxruntime (1.32) has no kernels for the opset 22 versions of the random ops, and random
# outputs cannot be compared between variants, so these models are only checked
RANDOM_OPS = {"RandomUniform", "RandomNormal", "RandomUniformLike", "RandomNormalLike"}

# onnxruntime (1.32) has no kernels for the opset 22 versions of these ops, so their models only
# run at lower opsets (the `--opset 18` variant)
OLD_KERNEL_OPS = {"MaxRoiPool", "RoiAlign"}

def opset_of(model):
    return next((entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")), 1)

def op_types(model):
    graphs = [model.graph]
    types = set()
    while graphs:
        graph = graphs.pop()
        for node in graph.node:
            types.add(node.op_type)
            for attribute in node.attribute:
                if attribute.HasField("g"):
                    graphs.append(attribute.g)
                graphs.extend(attribute.graphs)
    for function in model.functions:
        types.update(node.op_type for node in function.node)
    return types

failures = 0
models = 0
skipped = 0
old_kernels = 0
for seed, line in enumerate(open(sys.argv[1], encoding="utf-8")):
    name, *paths = line.rstrip("\n").split("\t")
    feeds = None
    reference = None
    for path in paths:
        models += 1
        try:
            model = onnx.load(path)
            onnx.checker.check_model(model, full_check=True)
            if op_types(model) & RANDOM_OPS:
                skipped += 1
                continue
            if op_types(model) & OLD_KERNEL_OPS and opset_of(model) >= 22:
                old_kernels += 1
                continue
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            if feeds is None:
                feeds = feeds_of(session, seed)
            outputs = session.run(None, feeds)
        except Exception as error:
            print(f"verify-onnx: {path}: {error}")
            failures += 1
            continue
        if reference is None:
            reference = (path, outputs)
            continue
        for index, (expected, actual) in enumerate(zip(reference[1], outputs)):
            same = expected.shape == actual.shape and np.allclose(
                expected.astype(np.float64), actual.astype(np.float64), rtol=1e-3, atol=1e-4, equal_nan=True)
            if not same:
                print(f"verify-onnx: {path}: output {index} differs from {reference[0]}")
                failures += 1
if skipped:
    print(f"verify-onnx: {skipped} models with random ops only checked with onnx.checker")
if old_kernels:
    print(f"verify-onnx: {old_kernels} models with ops onnxruntime runs only below opset 22 only checked with onnx.checker")
print(f"verify-onnx: {models} models checked, {failures} failures")
sys.exit(1 if failures else 0)
"#;

/// The command-line variants of every model.
const VARIANTS: [(&str, &[&str]); 3] =
	[("default", &[]), ("opset18", &["--opset", "18"]), ("functions", &["--functions"])];

/// The file system and stdin/stdout, as in the apps.
struct FileSystem {
	loader: FileSystemLoader,
}

impl Host for FileSystem {
	fn read(&mut self, path: &str) -> Result<Vec<u8>, IoError> {
		read_input(path)
	}

	fn write(&mut self, path: &str, data: &[u8]) -> Result<(), IoError> {
		write_output(path, data)
	}

	fn loader(&mut self) -> &mut dyn SourceLoader {
		&mut self.loader
	}
}

/// The complete-file blocks (```` ```sinnd ````) of a document.
fn complete_blocks(text: &str) -> Vec<String> {
	let text = text.replace("\r\n", "\n");
	let mut blocks = Vec::new();
	let mut lines = text.lines();
	while let Some(line) = lines.next() {
		if line != "```sinnd" {
			continue;
		}
		let mut code = String::new();
		for line in lines.by_ref() {
			if line.starts_with("```") {
				break;
			}
			code.push_str(line);
			code.push('\n');
		}
		blocks.push(code);
	}
	blocks
}

/// The names of the models of a file.
fn models_of(text: &str) -> Vec<String> {
	text.lines()
		.filter_map(|line| line.strip_prefix("model "))
		.map(|rest| rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect())
		.collect()
}

/// The source files to export: the export test models and the spec examples (written to `out`).
fn sources(out: &Path) -> Result<Vec<PathBuf>, String> {
	let root = workspace_root();
	let tests = root.join("crates").join("sinnd-onnx").join("tests").join("export");
	let mut files: Vec<PathBuf> = std::fs::read_dir(&tests)
		.map_err(|error| format!("{}: {error}", tests.display()))?
		.filter_map(|entry| entry.ok().map(|entry| entry.path()))
		.filter(|path| path.extension().is_some_and(|e| e == "sinnd"))
		.collect();
	files.sort();
	for document in ["sinnd-spec.md", "sinnd-interop.md"] {
		let path = root.join("doc").join(document);
		let text = std::fs::read_to_string(&path)
			.map_err(|error| format!("{}: {error}", path.display()))?;
		for (index, block) in complete_blocks(&text).into_iter().enumerate() {
			if models_of(&block).is_empty() {
				continue;
			}
			let stem = document.trim_end_matches(".md");
			let file = out.join(format!("{stem}-{index}.sinnd"));
			std::fs::write(&file, block).map_err(|error| format!("{}: {error}", file.display()))?;
			files.push(file);
		}
	}
	Ok(files)
}

pub fn verify_onnx(directory: Option<&Path>) -> Result<(), String> {
	let out = directory
		.map_or_else(|| workspace_root().join("target").join("verify-onnx"), Path::to_path_buf);
	std::fs::create_dir_all(&out).map_err(|error| format!("{}: {error}", out.display()))?;
	let mut host = FileSystem { loader: FileSystemLoader };
	let mut groups = String::new();
	let mut failures = Vec::new();
	let mut exported = 0;
	for file in sources(&out)? {
		let text = std::fs::read_to_string(&file)
			.map_err(|error| format!("{}: {error}", file.display()))?;
		let stem = file.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
		for model in models_of(&text) {
			let mut paths = Vec::new();
			for (variant, extra) in VARIANTS {
				let target = out.join(format!("{stem}-{model}-{variant}.onnx"));
				let mut args = vec![
					file.to_string_lossy().into_owned(),
					"-m".to_owned(),
					model.clone(),
					"-o".to_owned(),
					target.to_string_lossy().into_owned(),
				];
				args.extend(extra.iter().map(|arg| (*arg).to_owned()));
				let outcome = sinnd_onnx::run(args, &mut host);
				if outcome.exit.code() != 0 {
					failures.push(format!("{stem} {model} {variant}:\n{}", outcome.stderr));
					continue;
				}
				exported += 1;
				paths.push(target.to_string_lossy().into_owned());
			}
			groups.push_str(&format!("{model}\t{}\n", paths.join("\t")));
		}
	}
	println!("verify-onnx: {exported} models exported to {}", out.display());
	if !failures.is_empty() {
		return Err(failures.join("\n"));
	}
	let python = find_python()
		.ok_or("no Python with `onnx` and `onnxruntime` ($PYTHON, python3, python)")?;
	let list = out.join("models.txt");
	std::fs::write(&list, groups).map_err(|error| error.to_string())?;
	let status = Command::new(&python)
		.args(["-I", "-c", VERIFY_SCRIPT])
		.arg(&list)
		.status()
		.map_err(|error| format!("cannot run {python}: {error}"))?;
	if status.success() { Ok(()) } else { Err("models failed the checks (see above)".to_owned()) }
}

/// A Python interpreter with `onnx` and `onnxruntime`: `$PYTHON`, else `python3` or `python`.
fn find_python() -> Option<String> {
	let candidates: Vec<String> = match std::env::var("PYTHON") {
		Ok(python) => vec![python],
		Err(_) => vec!["python3".to_owned(), "python".to_owned()],
	};
	candidates.into_iter().find(|python| {
		Command::new(python)
			.args(["-I", "-c", "import onnx, onnxruntime"])
			.output()
			.is_ok_and(|output| output.status.success())
	})
}
