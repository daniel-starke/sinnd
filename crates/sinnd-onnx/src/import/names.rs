//! Names of an import (interop §5.1, §5.3): ONNX names become SiNND identifiers, and every name a
//! body binds is unique within its namespace (spec §6.1). Names of the standard library, the
//! builtins and the definitions of the file are taken, so imported values never shadow them.

use sinnd::semantics::builtins::Builtin;
use sinnd::token::Keyword;
use std::collections::BTreeSet;

/// Turns `text` into an identifier: characters other than letters, digits and `_` become `_`, a
/// leading digit gets `fallback` as prefix, and keywords get a `_` suffix. Empty text is
/// `fallback`.
pub(crate) fn sanitize(text: &str, fallback: &str) -> String {
	let mut name: String =
		text.chars().map(|c| if c.is_alphanumeric() || c == '_' { c } else { '_' }).collect();
	while name.contains("__") && name.len() > 2 {
		name = name.replace("__", "_");
	}
	let trimmed = name.trim_matches('_');
	let mut name = if trimmed.is_empty() { String::new() } else { trimmed.to_owned() };
	if name.is_empty() {
		return fallback.to_owned();
	}
	if name.chars().next().is_some_and(|c| !c.is_alphabetic()) {
		name = format!("{fallback}_{name}");
	}
	if Keyword::from_word(&name).is_some() {
		name.push('_');
	}
	name
}

/// The readable part of an ONNX value name: its last `/` segment without `#n` and `:output`
/// suffixes of stable ids (spec §15.1), sanitized.
pub(crate) fn base_name(onnx: &str, fallback: &str) -> String {
	let last = onnx.rsplit('/').next().unwrap_or(onnx);
	let last = last.split('#').next().unwrap_or(last);
	let last = match last.split_once(':') {
		Some((_, output)) if !output.is_empty() => output,
		_ => last,
	};
	if last.contains('~') {
		return fallback.to_owned();
	}
	sanitize(last, fallback)
}

/// A set of taken names.
#[derive(Debug, Clone, Default)]
pub(crate) struct Namespace {
	taken: BTreeSet<String>,
}

impl Namespace {
	/// A namespace in which the builtins and `reserved` are taken.
	pub fn new(reserved: &BTreeSet<String>) -> Namespace {
		let mut taken = reserved.clone();
		taken.extend(Builtin::ALL.iter().map(|builtin| builtin.name().to_owned()));
		taken.insert("_".to_owned());
		Namespace { taken }
	}

	pub fn is_taken(&self, name: &str) -> bool {
		self.taken.contains(name)
	}

	/// Takes `name` if it is free, else `name_2`, `name_3`, ...
	pub fn claim(&mut self, name: &str) -> String {
		if self.taken.insert(name.to_owned()) {
			return name.to_owned();
		}
		let mut index = 2;
		loop {
			let candidate = format!("{name}_{index}");
			if self.taken.insert(candidate.clone()) {
				return candidate;
			}
			index += 1;
		}
	}

	pub fn take(&mut self, name: &str) {
		self.taken.insert(name.to_owned());
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn makes_identifiers() {
		assert_eq!(sanitize("input.1", "x"), "input_1");
		assert_eq!(sanitize("1", "x"), "x_1");
		assert_eq!(sanitize("for", "x"), "for_");
		assert_eq!(sanitize("", "x"), "x");
		assert_eq!(base_name("GPT/for[0]/Block/Attention/Linear/y#2", "v"), "y");
		assert_eq!(base_name("Encoder/LSTMCell:h", "v"), "h");
		assert_eq!(base_name("~dims", "v"), "v");
		let mut names = Namespace::new(&BTreeSet::new());
		assert_eq!(names.claim("x"), "x");
		assert_eq!(names.claim("x"), "x_2");
		assert_eq!(names.claim("len"), "len_2");
	}
}
