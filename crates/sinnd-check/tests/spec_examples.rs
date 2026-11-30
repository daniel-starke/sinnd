//! Every ```` ```sinnd ```` block of `doc/sinnd-spec.md` and `doc/sinnd-interop.md` that is marked
//! as a complete file passes `sinnd-check` (AGENTS.md, spec first): exit code 0 and no errors,
//! every model elaborated. Warnings are fine: some blocks show std ops (W0001) or symbolic
//! `assert`s (W0003).

use sinnd::modules::{MemoryLoader, SourceLoader};
use sinnd_check::{Host, run};
use sinnd_cli::{ExitCode, IoError};

/// Serves one block as stdin; complete blocks import only the standard library.
struct BlockHost {
	block: Vec<u8>,
	loader: MemoryLoader,
}

impl Host for BlockHost {
	fn read(&mut self, _path: &str) -> Result<Vec<u8>, IoError> {
		Ok(self.block.clone())
	}

	fn write(&mut self, _path: &str, _data: &[u8]) -> Result<(), IoError> {
		Ok(())
	}

	fn loader(&mut self) -> &mut dyn SourceLoader {
		&mut self.loader
	}
}

/// The complete-file blocks of a Markdown document with their line numbers.
fn complete_blocks(text: &str) -> Vec<(usize, String)> {
	let text = text.replace("\r\n", "\n");
	let mut blocks = Vec::new();
	let mut lines = text.lines().enumerate();
	while let Some((index, line)) = lines.next() {
		if line != "```sinnd" {
			continue;
		}
		let mut code = String::new();
		for (_, line) in lines.by_ref() {
			if line.starts_with("```") {
				break;
			}
			code.push_str(line);
			code.push('\n');
		}
		blocks.push((index + 1, code));
	}
	blocks
}

#[test]
fn complete_spec_blocks_pass_sinnd_check() {
	let documents = [
		("doc/sinnd-spec.md", include_str!("../../../doc/sinnd-spec.md")),
		("doc/sinnd-interop.md", include_str!("../../../doc/sinnd-interop.md")),
	];
	let mut count = 0;
	let mut failures = Vec::new();
	for (document, text) in documents {
		for (line, code) in complete_blocks(text) {
			count += 1;
			let mut host = BlockHost { block: code.into_bytes(), loader: MemoryLoader::new() };
			let args = ["--dump", "graph", "-"].map(str::to_owned).to_vec();
			let outcome = run(args, &mut host);
			if outcome.exit != ExitCode::Success || outcome.stderr.contains(": error[") {
				failures.push(format!("{document}:{line}:\n{}", outcome.stderr));
			}
		}
	}
	assert!(count > 10, "only {count} complete blocks found");
	assert!(failures.is_empty(), "{}", failures.join("\n"));
}
