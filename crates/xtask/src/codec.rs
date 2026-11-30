//! `cargo xtask check-codec [<dir>]`: runs every `.onnx` file below `<dir>` through the protobuf
//! codec of `sinnd-onnx` (decode, encode, decode, encode; the two encodings must be equal) and,
//! with a local Python that has `onnx`, compares each re-encoded model field by field with the
//! original as the official package reads them. Without `<dir>` it takes the backend test models
//! that ship with the `onnx` package. Development check only.

use crate::font::workspace_root;
use sinnd_onnx::onnx::{decode_model, encode_model};
use std::path::{Path, PathBuf};
use std::process::Command;

/// Compares pairs of models (original, re-encoded) listed in the file `sys.argv[1]`. Unset
/// optional fields equal their defaults, since the codec does not keep explicit defaults; the
/// fields the codec does not model are ignored.
const COMPARE_SCRIPT: &str = r#"
import math, sys
import onnx
from google.protobuf.descriptor import FieldDescriptor

SKIPPED = {
    ("ModelProto", "training_info"),
    ("ModelProto", "configuration"),
    ("GraphProto", "quantization_annotation"),
    ("NodeProto", "device_configurations"),
}

def same(x, y):
    if isinstance(x, float):
        return (x != x and y != y) or (x == y and math.copysign(1, x) == math.copysign(1, y))
    return x == y

def repeated(field):
    if hasattr(field, "is_repeated"):
        return field.is_repeated
    return field.label == FieldDescriptor.LABEL_REPEATED

def compare(a, b, path):
    for field in a.DESCRIPTOR.fields:
        if (a.DESCRIPTOR.name, field.name) in SKIPPED:
            continue
        va, vb = getattr(a, field.name), getattr(b, field.name)
        here = path + "." + field.name
        message = field.type == FieldDescriptor.TYPE_MESSAGE
        if repeated(field):
            if len(va) != len(vb):
                return f"{here}: {len(va)} != {len(vb)} elements"
            for index, (x, y) in enumerate(zip(va, vb)):
                if message:
                    difference = compare(x, y, f"{here}[{index}]")
                    if difference:
                        return difference
                elif not same(x, y):
                    return f"{here}[{index}]: {x!r} != {y!r}"
        elif message:
            if a.HasField(field.name) != b.HasField(field.name):
                return f"{here}: presence differs"
            if a.HasField(field.name):
                difference = compare(va, vb, here)
                if difference:
                    return difference
        elif not same(va, vb):
            return f"{here}: {va!r} != {vb!r}"
    for oneof in a.DESCRIPTOR.oneofs:
        if a.WhichOneof(oneof.name) != b.WhichOneof(oneof.name):
            return f"{path}.{oneof.name}: {a.WhichOneof(oneof.name)} != {b.WhichOneof(oneof.name)}"
    return None

differences = 0
with open(sys.argv[1], encoding="utf-8") as pairs:
    for line in pairs:
        original, ours = line.rstrip("\n").split("\t")
        a = onnx.load(original, load_external_data=False)
        b = onnx.load(ours, load_external_data=False)
        difference = compare(a, b, "model")
        if difference:
            differences += 1
            print(f"{original}: {difference}")
sys.exit(1 if differences else 0)
"#;

/// A Python interpreter with the `onnx` package: `$PYTHON`, else `python3` or `python`.
fn find_python() -> Option<String> {
	let candidates: Vec<String> = match std::env::var("PYTHON") {
		Ok(python) => vec![python],
		Err(_) => vec!["python3".to_owned(), "python".to_owned()],
	};
	candidates.into_iter().find(|python| {
		Command::new(python)
			.args(["-I", "-c", "import onnx"])
			.output()
			.is_ok_and(|output| output.status.success())
	})
}

fn onnx_test_data(python: &str) -> Result<PathBuf, String> {
	let script = "import os, onnx; print(os.path.join(os.path.dirname(onnx.__file__), 'backend', 'test', 'data'))";
	let output = Command::new(python)
		.args(["-I", "-c", script])
		.output()
		.map_err(|error| format!("cannot run {python}: {error}"))?;
	let text = String::from_utf8_lossy(&output.stdout);
	Ok(PathBuf::from(text.trim()))
}

fn collect_models(directory: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
	let entries = std::fs::read_dir(directory)
		.map_err(|error| format!("cannot read {}: {error}", directory.display()))?;
	for entry in entries {
		let path = entry.map_err(|error| error.to_string())?.path();
		if path.is_dir() {
			collect_models(&path, out)?;
		} else if path.extension().is_some_and(|extension| extension == "onnx") {
			out.push(path);
		}
	}
	Ok(())
}

pub fn check_codec(directory: Option<&Path>) -> Result<(), String> {
	let python = find_python();
	let directory = match (directory, &python) {
		(Some(directory), _) => directory.to_path_buf(),
		(None, Some(python)) => onnx_test_data(python)?,
		(None, None) => {
			return Err("no <dir> given and no Python with the `onnx` package found".to_owned());
		}
	};
	let mut models = Vec::new();
	collect_models(&directory, &mut models)?;
	models.sort();
	if models.is_empty() {
		return Err(format!("no .onnx files below {}", directory.display()));
	}

	let output = workspace_root().join("target").join("check-codec");
	let _ = std::fs::remove_dir_all(&output);
	std::fs::create_dir_all(&output).map_err(|error| error.to_string())?;
	let mut failures = Vec::new();
	let mut pairs = String::new();
	let mut decoded = 0usize;
	let mut identical = 0usize;
	for (index, path) in models.iter().enumerate() {
		let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
		let model = match decode_model(&bytes) {
			Ok(model) => model,
			Err(error) => {
				failures.push(format!("{}: {error}", path.display()));
				continue;
			}
		};
		decoded += 1;
		let encoded = encode_model(&model);
		match decode_model(&encoded).map(|again| encode_model(&again)) {
			Ok(again) if again == encoded => {}
			Ok(_) => failures.push(format!("{}: re-encoding is not stable", path.display())),
			Err(error) => failures.push(format!("{}: re-encoded model: {error}", path.display())),
		}
		if encoded == bytes {
			identical += 1;
		}
		let ours = output.join(format!("{index}.onnx"));
		std::fs::write(&ours, &encoded).map_err(|error| error.to_string())?;
		pairs.push_str(&format!("{}\t{}\n", path.display(), ours.display()));
	}
	println!(
		"check-codec: {} models, {decoded} decoded, {identical} re-encoded to identical bytes",
		models.len()
	);

	match python {
		Some(python) => {
			let list = output.join("pairs.txt");
			std::fs::write(&list, pairs).map_err(|error| error.to_string())?;
			let status = Command::new(&python)
				.args(["-I", "-c", COMPARE_SCRIPT])
				.arg(&list)
				.status()
				.map_err(|error| format!("cannot run {python}: {error}"))?;
			if !status.success() {
				failures.push("re-encoded models differ from the originals (see above)".to_owned());
			} else {
				println!(
					"check-codec: all re-encoded models equal the originals as onnx reads them"
				);
			}
		}
		None => println!("check-codec: no Python with `onnx`; field comparison skipped"),
	}

	if failures.is_empty() { Ok(()) } else { Err(failures.join("\n")) }
}
