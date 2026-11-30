//! Source files and positions: a [`SourceMap`] owns the text of every loaded file, a [`Span`] is a
//! byte range in one of them, and [`LineCol`] is the human-readable position of a byte offset
//! (1-based line and column, columns counted in characters).

use crate::diag::{Code, Diagnostic, Diagnostics};
use std::fmt;

/// Identifies one file of a [`SourceMap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct SourceId(usize);

/// Byte range `start..end` in one source file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Span {
	pub source: SourceId,
	pub start: usize,
	pub end: usize,
}

impl Span {
	/// Creates a span; `end` is raised to `start` if it lies before it.
	///
	/// @param[in] source - file of the span
	/// @param[in] start - first byte
	/// @param[in] end - byte after the last one
	pub fn new(source: SourceId, start: usize, end: usize) -> Self {
		Span { source, start, end: end.max(start) }
	}

	/// Returns an empty span at `offset`.
	///
	/// @param[in] source - file of the span
	/// @param[in] offset - byte offset
	pub fn at(source: SourceId, offset: usize) -> Self {
		Span { source, start: offset, end: offset }
	}

	/// Returns the number of bytes covered.
	pub fn len(&self) -> usize {
		self.end.saturating_sub(self.start)
	}

	/// Returns `true` if the span covers no byte.
	pub fn is_empty(&self) -> bool {
		self.end <= self.start
	}

	/// Returns the smallest span covering `self` and `other` (both in the same file).
	///
	/// @param[in] other - span to include
	pub fn to(&self, other: Span) -> Span {
		Span {
			source: self.source,
			start: self.start.min(other.start),
			end: self.end.max(other.end),
		}
	}
}

/// Line and column of a position, both 1-based. The column counts characters, not bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LineCol {
	pub line: usize,
	pub column: usize,
}

impl fmt::Display for LineCol {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "{}:{}", self.line, self.column)
	}
}

/// One loaded file: its name for messages, its text and the start offset of every line.
#[derive(Debug, Clone)]
pub struct SourceFile {
	name: String,
	text: String,
	/// Byte offset of the first character of every line; the first entry is 0.
	line_starts: Vec<usize>,
}

impl SourceFile {
	fn new(name: String, mut text: String) -> Self {
		if text.starts_with('\u{feff}') {
			text.drain(..'\u{feff}'.len_utf8());
		}
		let line_starts = std::iter::once(0)
			.chain(text.bytes().enumerate().filter(|&(_, b)| b == b'\n').map(|(i, _)| i + 1))
			.collect();
		SourceFile { name, text, line_starts }
	}

	/// Returns the file name as given when the file was added.
	pub fn name(&self) -> &str {
		&self.name
	}

	/// Returns the text without a leading byte order mark.
	pub fn text(&self) -> &str {
		&self.text
	}

	/// Returns the number of lines; a final line break starts an empty last line.
	pub fn line_count(&self) -> usize {
		self.line_starts.len()
	}

	/// Returns the line and column of a byte offset. Offsets past the end give the end position,
	/// offsets inside a multi-byte character the position of that character.
	///
	/// @param[in] offset - byte offset
	pub fn line_col(&self, offset: usize) -> LineCol {
		let offset = offset.min(self.text.len());
		let line_index =
			self.line_starts.partition_point(|&start| start <= offset).saturating_sub(1);
		let line_start = self.line_starts.get(line_index).copied().unwrap_or(0);
		let column = self.text.get(line_start..).map_or(0, |rest| {
			rest.char_indices()
				.take_while(|&(i, c)| line_start + i + c.len_utf8() <= offset)
				.count()
		});
		LineCol { line: line_index + 1, column: column + 1 }
	}

	/// Returns the byte range of a 1-based line without its line break (`\n` or `\r\n`), or
	/// `None` if there is no such line.
	///
	/// @param[in] line - 1-based line number
	pub fn line_range(&self, line: usize) -> Option<std::ops::Range<usize>> {
		let start = *self.line_starts.get(line.checked_sub(1)?)?;
		let mut end = self.line_starts.get(line).map_or(self.text.len(), |&next| next - 1);
		if end > start && self.text.as_bytes().get(end - 1) == Some(&b'\r') {
			end -= 1;
		}
		Some(start..end)
	}

	/// Returns the text of a 1-based line without its line break.
	///
	/// @param[in] line - 1-based line number
	pub fn line_text(&self, line: usize) -> Option<&str> {
		self.text.get(self.line_range(line)?)
	}
}

/// All source files of one run.
#[derive(Debug, Clone, Default)]
pub struct SourceMap {
	files: Vec<SourceFile>,
}

impl SourceMap {
	/// Creates an empty source map.
	pub fn new() -> Self {
		SourceMap::default()
	}

	/// Adds a file and returns its id. A leading byte order mark is dropped, so offsets and columns
	/// start at the first real character.
	///
	/// @param[in] name - file name for messages
	/// @param[in] text - file content
	pub fn add(&mut self, name: impl Into<String>, text: impl Into<String>) -> SourceId {
		self.files.push(SourceFile::new(name.into(), text.into()));
		SourceId(self.files.len() - 1)
	}

	/// Adds a file given as raw bytes. Invalid UTF-8 is replaced by U+FFFD so the file can still be
	/// shown in messages, and the byte offset (in the stored text) of the first invalid sequence is
	/// returned as error.
	///
	/// @param[in] name - file name for messages
	/// @param[in] bytes - file content
	pub fn add_bytes(
		&mut self,
		name: impl Into<String>,
		bytes: Vec<u8>,
	) -> (SourceId, Result<(), usize>) {
		match String::from_utf8(bytes) {
			Ok(text) => (self.add(name, text), Ok(())),
			Err(error) => {
				let valid_up_to = error.utf8_error().valid_up_to();
				let text = String::from_utf8_lossy(error.as_bytes()).into_owned();
				let id = self.add(name, text);
				let bom = if error.as_bytes().starts_with("\u{feff}".as_bytes()) { 3 } else { 0 };
				(id, Err(valid_up_to.saturating_sub(bom)))
			}
		}
	}

	/// Adds a file given as raw bytes like [`SourceMap::add_bytes`] and reports invalid UTF-8 to
	/// `diagnostics`. Callers should not lex a file with this error: its replacement characters
	/// would give follow-up errors.
	///
	/// @param[in] name - file name for messages
	/// @param[in] bytes - file content
	/// @param[in,out] diagnostics - receives the encoding error
	pub fn add_checked(
		&mut self,
		name: impl Into<String>,
		bytes: Vec<u8>,
		diagnostics: &mut Diagnostics,
	) -> SourceId {
		let (id, result) = self.add_bytes(name, bytes);
		if let Err(offset) = result {
			let end = self
				.text(id)
				.get(offset..)
				.and_then(|rest| rest.chars().next())
				.map_or(0, char::len_utf8);
			diagnostics.push(
				Diagnostic::new(
					Code::InvalidUtf8,
					Span::new(id, offset, offset + end),
					"file is not valid UTF-8",
				)
				.with_note("SiNND files are UTF-8 text"),
			);
		}
		id
	}

	/// Returns a file, or `None` for an id of another map.
	///
	/// @param[in] id - file id
	pub fn file(&self, id: SourceId) -> Option<&SourceFile> {
		self.files.get(id.0)
	}

	/// Returns the text of a file, or `""` for an unknown id.
	///
	/// @param[in] id - file id
	pub fn text(&self, id: SourceId) -> &str {
		self.file(id).map_or("", SourceFile::text)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn line_col_counts_characters() {
		let mut map = SourceMap::new();
		let id = map.add("a.sinnd", "ab\nαβγ x\n");
		let file = map.file(id).unwrap();
		assert_eq!(file.line_col(0), LineCol { line: 1, column: 1 });
		assert_eq!(file.line_col(2), LineCol { line: 1, column: 3 });
		assert_eq!(file.line_col(3), LineCol { line: 2, column: 1 });
		// `x` is behind three two-byte letters and a space
		assert_eq!(file.line_col(10), LineCol { line: 2, column: 5 });
		// inside `β`
		assert_eq!(file.line_col(6), LineCol { line: 2, column: 2 });
		assert_eq!(file.line_col(12), LineCol { line: 3, column: 1 });
		assert_eq!(file.line_col(1000), LineCol { line: 3, column: 1 });
	}

	#[test]
	fn lines_without_line_breaks() {
		let mut map = SourceMap::new();
		let id = map.add("a", "one\r\ntwo\n\nlast");
		let file = map.file(id).unwrap();
		assert_eq!(file.line_count(), 4);
		assert_eq!(file.line_text(1), Some("one"));
		assert_eq!(file.line_text(2), Some("two"));
		assert_eq!(file.line_text(3), Some(""));
		assert_eq!(file.line_text(4), Some("last"));
		assert_eq!(file.line_text(0), None);
		assert_eq!(file.line_text(5), None);
	}

	#[test]
	fn byte_order_mark_is_dropped() {
		let mut map = SourceMap::new();
		let id = map.add("a", "\u{feff}x");
		assert_eq!(map.text(id), "x");
		assert_eq!(map.file(id).unwrap().line_col(0), LineCol { line: 1, column: 1 });
	}

	#[test]
	fn invalid_utf8_is_replaced() {
		let mut map = SourceMap::new();
		let (id, result) = map.add_bytes("a", b"ab\xffc".to_vec());
		assert_eq!(result, Err(2));
		assert_eq!(map.text(id), "ab\u{fffd}c");
		let (id, result) = map.add_bytes("b", "\u{feff}x\u{e9}".as_bytes().to_vec());
		assert_eq!(result, Ok(()));
		assert_eq!(map.text(id), "x\u{e9}");
	}

	#[test]
	fn unknown_id_is_harmless() {
		let mut other = SourceMap::new();
		other.add("a", "x");
		other.add("b", "y");
		let id = other.add("c", "z");
		let map = SourceMap::new();
		assert!(map.file(id).is_none());
		assert_eq!(map.text(id), "");
	}

	#[test]
	fn span_helpers() {
		let id = SourceId(0);
		let span = Span::new(id, 4, 2);
		assert!(span.is_empty());
		assert_eq!(Span::new(id, 1, 3).to(Span::new(id, 5, 6)), Span::new(id, 1, 6));
		assert_eq!(Span::new(id, 1, 3).len(), 2);
	}
}
