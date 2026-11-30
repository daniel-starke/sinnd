//! File system access for module loading (spec §4): the [`FileSystemLoader`] reads imported
//! files, and [`root_path`] turns a command-line file name into the `/`-separated root path that
//! [`sinnd::modules::load_program`] resolves imports against.

use crate::files::{STDIO, display_name};
use sinnd::modules::{LoadError, SourceLoader};
use std::io::ErrorKind;
use std::path::{Component, Path};

/// Reads imported files from the file system; paths are relative to the current directory.
#[derive(Debug, Clone, Copy, Default)]
pub struct FileSystemLoader;

impl SourceLoader for FileSystemLoader {
	fn load(&mut self, path: &str) -> Result<Vec<u8>, LoadError> {
		std::fs::read(Path::new(path)).map_err(|error| match error.kind() {
			ErrorKind::NotFound => LoadError::NotFound,
			ErrorKind::PermissionDenied => LoadError::PermissionDenied,
			_ => LoadError::Failed,
		})
	}
}

/// Returns the root path of the module system for a command-line file name: its components joined
/// with `/` (so `dir\a.sinnd` on Windows gives `dir/a.sinnd`), or `<stdin>` for `-`, whose
/// imports resolve against the current directory.
///
/// @param[in] path - file name as given on the command line
pub fn root_path(path: &str) -> String {
	if path == STDIO {
		return display_name(path, false).to_owned();
	}
	let mut root = String::new();
	for component in Path::new(path).components() {
		let part = match component {
			// a Windows drive such as `C:`, followed by `RootDir`
			Component::Prefix(prefix) => {
				root.push_str(&prefix.as_os_str().to_string_lossy());
				continue;
			}
			Component::RootDir => {
				root.push('/');
				continue;
			}
			Component::CurDir => ".".into(),
			Component::ParentDir => "..".into(),
			Component::Normal(part) => part.to_string_lossy(),
		};
		if !root.is_empty() && !root.ends_with('/') {
			root.push('/');
		}
		root.push_str(&part);
	}
	root
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn root_paths_use_slashes() {
		assert_eq!(root_path("-"), "<stdin>");
		assert_eq!(root_path("a.sinnd"), "a.sinnd");
		assert_eq!(root_path("dir/sub/a.sinnd"), "dir/sub/a.sinnd");
		assert_eq!(root_path("./a.sinnd"), "./a.sinnd");
		assert_eq!(root_path("dir//a.sinnd"), "dir/a.sinnd");
		assert_eq!(root_path("../a.sinnd"), "../a.sinnd");
		assert_eq!(root_path("/abs/a.sinnd"), "/abs/a.sinnd");
	}

	#[test]
	fn missing_files_are_not_found() {
		let mut loader = FileSystemLoader;
		let path = std::env::temp_dir().join(format!("sinnd-cli-{}-missing", std::process::id()));
		let path = root_path(&path.to_string_lossy());
		assert_eq!(loader.load(&path), Err(LoadError::NotFound));
	}
}
