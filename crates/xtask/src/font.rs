//! `cargo xtask update-font`: downloads the pinned DejaVu Sans release, subsets its regular and
//! bold faces to the required characters and writes the subsets to `sinnd-render/assets/` and
//! their metrics to `sinnd-render/src/font_metrics.rs`.

use crate::sha256::sha256_hex;
use crate::subset::{Font, SubsetMetrics};
use crate::zip::read_entry;
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

const RELEASE_URL: &str = "https://github.com/dejavu-fonts/dejavu-fonts/releases/download/version_2_37/dejavu-fonts-ttf-2.37.zip";
const RELEASE_SHA256: &str = "7576310b219e04159d35ff61dd4a4ec4cdba4f35c00e002a136f00e96a908b0a";
const RELEASE_NAME: &str = "DejaVu Sans 2.37";
const ARCHIVE_DIRECTORY: &str = "dejavu-fonts-ttf-2.37";

/// The faces to subset: archive entry, subset file name, metrics name, doc line.
const FACES: [(&str, &str, &str, &str); 2] = [
	("ttf/DejaVuSans.ttf", "DejaVuSans-subset.ttf", "REGULAR", "DejaVu Sans, regular."),
	("ttf/DejaVuSans-Bold.ttf", "DejaVuSans-Bold-subset.ttf", "BOLD", "DejaVu Sans, bold."),
];

/// Characters the renderer may draw: ASCII, Latin-1, Latin Extended-A, Greek, super- and
/// subscripts (identifiers such as `Wₒ`, spec §3.3), the Unicode operators (spec §8.4) and the
/// punctuation of chart labels. The task fails if a face lacks one of them.
pub fn required_characters() -> Vec<char> {
	let mut ranges: Vec<(u32, u32)> = vec![
		(0x20, 0x7E),
		(0xA0, 0xFF),
		(0x100, 0x17F),
		(0x386, 0x386),
		(0x388, 0x38A),
		(0x38C, 0x38C),
		(0x38E, 0x3A1),
		(0x3A3, 0x3CE),
		(0x2070, 0x2071),
		(0x2074, 0x208E),
		(0x2090, 0x209C),
	];
	for c in "ϑϕϵϖϱ√⊙÷×·≠≤≥→←↻…–—•∞⊗∑∏∂∇‖′″‘’“”".chars()
	{
		ranges.push((u32::from(c), u32::from(c)));
	}
	let mut chars: Vec<char> =
		ranges.iter().flat_map(|(start, end)| *start..=*end).filter_map(char::from_u32).collect();
	chars.sort_unstable();
	chars.dedup();
	chars
}

pub(crate) fn workspace_root() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

/// Returns the release archive: `source` if given, else the cached or downloaded file.
fn release_archive(source: Option<&Path>) -> Result<Vec<u8>, String> {
	let path = match source {
		Some(path) => path.to_path_buf(),
		None => {
			let directory = workspace_root().join("target").join("xtask");
			std::fs::create_dir_all(&directory)
				.map_err(|error| format!("{}: {error}", directory.display()))?;
			let path = directory.join("dejavu-fonts-ttf-2.37.zip");
			let cached = std::fs::read(&path).is_ok_and(|data| sha256_hex(&data) == RELEASE_SHA256);
			if !cached {
				eprintln!("xtask: downloading {RELEASE_URL}");
				let status = Command::new("curl")
					.args(["-fsSL", "-o"])
					.arg(&path)
					.arg(RELEASE_URL)
					.status()
					.map_err(|error| format!("cannot run curl: {error}"))?;
				if !status.success() {
					return Err(format!("curl failed with {status}"));
				}
			}
			path
		}
	};
	let data = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
	let digest = sha256_hex(&data);
	if digest != RELEASE_SHA256 {
		return Err(format!(
			"{}: SHA-256 {digest} differs from the pinned {RELEASE_SHA256}",
			path.display()
		));
	}
	Ok(data)
}

/// A character literal that keeps the generated file ASCII.
fn char_literal(c: char) -> String {
	match c {
		'\'' => "'\\''".to_owned(),
		'\\' => "'\\\\'".to_owned(),
		' '..='~' => format!("'{c}'"),
		_ => format!("'\\u{{{:x}}}'", u32::from(c)),
	}
}

fn write_metrics(out: &mut String, name: &str, doc: &str, bold: bool, metrics: &SubsetMetrics) {
	let _ = writeln!(out, "\n/// {doc}");
	let _ = writeln!(out, "pub static {name}: FontMetrics = FontMetrics {{");
	let _ = writeln!(out, "\tbold: {bold},");
	let _ = writeln!(out, "\tunits_per_em: {},", metrics.units_per_em);
	let _ = writeln!(out, "\tascender: {},", metrics.ascender);
	let _ = writeln!(out, "\tdescender: {},", metrics.descender);
	let _ = writeln!(out, "\tline_gap: {},", metrics.line_gap);
	let _ = writeln!(out, "\tcap_height: {},", metrics.cap_height);
	let _ = writeln!(out, "\tx_height: {},", metrics.x_height);
	let _ = writeln!(out, "\tmissing_advance: {},", metrics.missing_advance);
	let _ = writeln!(out, "\tadvances: &[");
	for (c, advance) in &metrics.advances {
		let _ = writeln!(out, "\t\t({}, {advance}),", char_literal(*c));
	}
	let _ = writeln!(out, "\t],");
	let _ = writeln!(out, "\tkerning: &[");
	for (left, right, value) in &metrics.kerning {
		let _ = writeln!(out, "\t\t({}, {}, {value}),", char_literal(*left), char_literal(*right));
	}
	let _ = writeln!(out, "\t],");
	let _ = writeln!(out, "}};");
}

/// Runs the task; `source` is a local copy of the release archive.
pub fn update_font(source: Option<&Path>) -> Result<(), String> {
	let archive = release_archive(source)?;
	let chars = required_characters();
	let render = workspace_root().join("crates").join("sinnd-render");
	let assets = render.join("assets");
	std::fs::create_dir_all(&assets).map_err(|error| format!("{}: {error}", assets.display()))?;
	let mut metrics_file = format!(
		"//! **Generated** by `cargo xtask update-font` from {RELEASE_NAME}; do not edit. Advances and\n\
		 //! `kern` pairs of the embedded font subsets, in font units, sorted by character.\n\n\
		 use crate::font::FontMetrics;\n"
	);
	for (entry, file, name, doc) in FACES {
		let entry_path = format!("{ARCHIVE_DIRECTORY}/{entry}");
		let data = read_entry(&archive, &entry_path).map_err(|error| error.to_string())?;
		let font = Font::parse(&data).map_err(|error| format!("{entry}: {error}"))?;
		let subset = font.subset(&chars).map_err(|error| format!("{entry}: {error}"))?;
		let path = assets.join(file);
		std::fs::write(&path, &subset.font)
			.map_err(|error| format!("{}: {error}", path.display()))?;
		eprintln!(
			"xtask: {} ({} bytes, {} characters, {} kerning pairs)",
			path.display(),
			subset.font.len(),
			subset.metrics.advances.len(),
			subset.metrics.kerning.len()
		);
		write_metrics(&mut metrics_file, name, doc, name == "BOLD", &subset.metrics);
	}
	let license_entry = format!("{ARCHIVE_DIRECTORY}/LICENSE");
	let license = read_entry(&archive, &license_entry).map_err(|error| error.to_string())?;
	let license = String::from_utf8_lossy(&license).replace("\r\n", "\n");
	let license_path = assets.join("LICENSE-DejaVu.txt");
	std::fs::write(&license_path, license)
		.map_err(|error| format!("{}: {error}", license_path.display()))?;
	let metrics_path = render.join("src").join("font_metrics.rs");
	std::fs::write(&metrics_path, metrics_file)
		.map_err(|error| format!("{}: {error}", metrics_path.display()))?;
	let status = Command::new("rustfmt")
		.arg("--edition")
		.arg("2024")
		.arg(&metrics_path)
		.current_dir(workspace_root())
		.status()
		.map_err(|error| format!("cannot run rustfmt: {error}"))?;
	if !status.success() {
		return Err(format!("rustfmt failed with {status}"));
	}
	eprintln!("xtask: {}", metrics_path.display());
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn required_characters_cover_the_unicode_operators_8_4() {
		let chars = required_characters();
		for c in "√⊙÷≠≤≥×αβσΔₒ₀ⁱ…".chars() {
			assert!(chars.contains(&c), "{c}");
		}
		assert!(chars.windows(2).all(|pair| pair[0] < pair[1]));
	}

	#[test]
	fn char_literals_stay_ascii() {
		assert_eq!(char_literal('a'), "'a'");
		assert_eq!(char_literal('\''), "'\\''");
		assert_eq!(char_literal('\\'), "'\\\\'");
		assert_eq!(char_literal('√'), "'\\u{221a}'");
	}
}
