//! Module paths: file imports are relative `/`-separated paths (spec §4), resolved against the
//! directory of the importing file and normalized lexically. Paths are plain strings, never
//! `std::path`, so diagnostics show the same file names on every platform; the loader of an app
//! maps them to the file system.

use std::fmt;

/// Why the string of a file import is not a valid import path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImportPathError {
	Empty,
	Backslash,
	Absolute,
	/// A `:`, as in a drive letter (`C:`), which is not portable.
	Colon,
	/// `a//b` or a trailing `/`.
	EmptyComponent,
}

impl fmt::Display for ImportPathError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(match self {
			ImportPathError::Empty => "the path is empty",
			ImportPathError::Backslash => "paths separate directories with `/`, not `\\`",
			ImportPathError::Absolute => "paths are relative to the importing file",
			ImportPathError::Colon => "paths cannot contain `:`",
			ImportPathError::EmptyComponent => "paths cannot contain empty components",
		})
	}
}

/// Checks the string of a file import: a non-empty relative path with `/` separators, no `\`,
/// no `:` and no empty components (spec §4).
///
/// @param[in] path - import string as written
pub fn check_import_path(path: &str) -> Result<(), ImportPathError> {
	if path.is_empty() {
		Err(ImportPathError::Empty)
	} else if path.contains('\\') {
		Err(ImportPathError::Backslash)
	} else if path.starts_with('/') {
		Err(ImportPathError::Absolute)
	} else if path.contains(':') {
		Err(ImportPathError::Colon)
	} else if path.split('/').any(str::is_empty) {
		Err(ImportPathError::EmptyComponent)
	} else {
		Ok(())
	}
}

/// Returns the path of an import relative to the file `importer`: the directory of `importer`
/// joined with `relative`, normalized by [`normalize_path`].
///
/// @param[in] importer - normalized path of the importing file
/// @param[in] relative - checked import path
pub fn join_import_path(importer: &str, relative: &str) -> String {
	match importer.rfind('/') {
		Some(slash) => normalize_path(&format!("{}/{relative}", &importer[..=slash])),
		None => normalize_path(relative),
	}
}

/// Normalizes a `/`-separated path lexically: drops `.` and empty components and resolves `..`
/// against the component before it. A leading `/` and a first component ending in `:` (a drive
/// as in `C:/`) are kept and never removed by `..`; a relative path keeps leading `..`.
///
/// @param[in] path - path to normalize
pub fn normalize_path(path: &str) -> String {
	let absolute = path.starts_with('/');
	let mut parts = path.split('/');
	let mut anchor: Option<&str> = None;
	if !absolute {
		let mut peek = parts.clone();
		if let Some(first) = peek.next().filter(|first| first.ends_with(':')) {
			anchor = Some(first);
			parts = peek;
		}
	}
	let anchored = absolute || anchor.is_some();
	let mut components: Vec<&str> = Vec::new();
	for part in parts {
		match part {
			"" | "." => {}
			".." => match components.last() {
				Some(&last) if last != ".." => {
					components.pop();
				}
				_ if anchored => {}
				_ => components.push(".."),
			},
			_ => components.push(part),
		}
	}
	let body = components.join("/");
	match (absolute, anchor) {
		(true, _) => format!("/{body}"),
		(false, Some(drive)) => format!("{drive}/{body}"),
		(false, None) if body.is_empty() => ".".to_owned(),
		(false, None) => body,
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn import_paths_are_relative_with_slashes_4() {
		assert_eq!(check_import_path("blocks.sinnd"), Ok(()));
		assert_eq!(check_import_path("vision/vit.sinnd"), Ok(()));
		assert_eq!(check_import_path("../lib/./a.sinnd"), Ok(()));
		assert_eq!(check_import_path(""), Err(ImportPathError::Empty));
		assert_eq!(check_import_path("a\\b.sinnd"), Err(ImportPathError::Backslash));
		assert_eq!(check_import_path("/a.sinnd"), Err(ImportPathError::Absolute));
		assert_eq!(check_import_path("C:/a.sinnd"), Err(ImportPathError::Colon));
		assert_eq!(check_import_path("a//b.sinnd"), Err(ImportPathError::EmptyComponent));
		assert_eq!(check_import_path("a/"), Err(ImportPathError::EmptyComponent));
	}

	#[test]
	fn joins_relative_to_the_importing_file() {
		assert_eq!(join_import_path("a.sinnd", "b.sinnd"), "b.sinnd");
		assert_eq!(join_import_path("x/a.sinnd", "b.sinnd"), "x/b.sinnd");
		assert_eq!(join_import_path("x/y/a.sinnd", "../b.sinnd"), "x/b.sinnd");
		assert_eq!(join_import_path("a.sinnd", "../b.sinnd"), "../b.sinnd");
		assert_eq!(join_import_path("../a.sinnd", "../b.sinnd"), "../../b.sinnd");
		assert_eq!(join_import_path("/x/a.sinnd", "../../b.sinnd"), "/b.sinnd");
		assert_eq!(join_import_path("C:/x/a.sinnd", "./v/b.sinnd"), "C:/x/v/b.sinnd");
		assert_eq!(join_import_path("C:/a.sinnd", "../b.sinnd"), "C:/b.sinnd");
	}

	#[test]
	fn normalizes_lexically() {
		assert_eq!(normalize_path("./a.sinnd"), "a.sinnd");
		assert_eq!(normalize_path("x/./y/../a.sinnd"), "x/a.sinnd");
		assert_eq!(normalize_path("x/.."), ".");
		assert_eq!(normalize_path("../../a"), "../../a");
		assert_eq!(normalize_path("/../a"), "/a");
		assert_eq!(normalize_path("C:"), "C:/");
		assert_eq!(normalize_path("<stdin>"), "<stdin>");
	}
}
