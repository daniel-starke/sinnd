//! Syntax highlighting for editors: the class of every token and comment of a text, either for
//! the whole text at once or line by line with a [`LineState`] carried from line to line, so an
//! editor can restyle from the line of a change and stop as soon as the state after a line is the
//! one it had before. Both ways give the same classes for every byte (tested), and neither needs
//! the parser.

use crate::diag::{Code, Diagnostics};
use crate::lexer::{Lexed, Previous, lex, lex_line};
use crate::source::SourceId;
use crate::token::{Keyword, TokenKind};

pub use crate::lexer::LineState;

/// What a highlighted range is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TokenClass {
	/// `# ...`
	Comment,
	Keyword,
	/// `true`, `false`, `nothing`.
	Constant,
	/// Integer and float literals.
	Number,
	/// String literals, including their quotes.
	String,
	/// Symbol literals `:name` (spec §3.5).
	Symbol,
	Identifier,
	/// The name after `op`, `layer` or `model`.
	DefinitionName,
	/// `@` and the name of an annotation (spec §13).
	Annotation,
	/// Arithmetic, comparison and logical operators, also `'` (transpose).
	Operator,
	/// `(`, `)`, `[`, `]`, `{`, `}`.
	Bracket,
	/// `,`, `;`, `:`, `.`, `...`, `->`, `=`, `|`.
	Punctuation,
	/// Text the lexer rejects: invalid characters, misplaced `'`, invalid escapes and number
	/// literals, unmatched closing brackets.
	Invalid,
}

/// A range of bytes with its class. Ranges are sorted, do not overlap and leave out blanks and
/// line breaks between tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Highlight {
	pub start: usize,
	pub end: usize,
	pub class: TokenClass,
}

/// Highlights a whole text.
pub fn highlight(text: &str) -> Vec<Highlight> {
	let mut diagnostics = Diagnostics::with_error_limit(usize::MAX);
	let lexed = lex(SourceId::default(), text, &mut diagnostics);
	let mut highlights = Vec::with_capacity(lexed.tokens.len() + lexed.comments.len());
	collect(&lexed, Previous::Nothing, &diagnostics, &mut highlights);
	highlights
}

/// Highlights one line of a text, including its line break, given the state at its start
/// ([`LineState::new`] for the first line). The ranges are offsets into `line`; a token that
/// continues on the next line (a string) ends with the line.
///
/// @param[in] line - text of the line with its line break, if any
/// @param[in] state - state at the start of the line
/// @param[out] highlights - receives the ranges of the line (appended)
/// @return the state at the start of the next line
pub fn highlight_line(line: &str, state: &LineState, highlights: &mut Vec<Highlight>) -> LineState {
	let mut diagnostics = Diagnostics::with_error_limit(usize::MAX);
	let (lexed, next) = lex_line(SourceId::default(), line, state, &mut diagnostics);
	collect(&lexed, state.previous(), &diagnostics, highlights);
	next
}

fn collect(
	lexed: &Lexed,
	mut previous: Previous,
	diagnostics: &Diagnostics,
	highlights: &mut Vec<Highlight>,
) {
	let first = highlights.len();
	let mut comments = lexed.comments.iter().peekable();
	for token in &lexed.tokens {
		while let Some(comment) = comments.next_if(|comment| comment.start < token.span.start) {
			highlights.push(Highlight {
				start: comment.start,
				end: comment.end,
				class: TokenClass::Comment,
			});
		}
		if let Some(class) = class_of(&token.kind, previous) {
			highlights.push(Highlight { start: token.span.start, end: token.span.end, class });
		}
		previous = Previous::of(&token.kind);
	}
	for comment in comments {
		highlights.push(Highlight {
			start: comment.start,
			end: comment.end,
			class: TokenClass::Comment,
		});
	}
	for diagnostic in diagnostics.items() {
		if marks_invalid(diagnostic.code) {
			paint(highlights, first, diagnostic.span.start, diagnostic.span.end);
		}
	}
}

/// The lexical errors that concern only the text they point at. Unterminated strings and
/// unclosed brackets are left out: they are the normal state while typing and are only known at
/// the end of the text.
fn marks_invalid(code: Code) -> bool {
	matches!(
		code,
		Code::InvalidCharacter
			| Code::MisplacedTranspose
			| Code::InvalidEscape
			| Code::InvalidDigitSeparator
			| Code::IntegerTooLarge
			| Code::FloatOutOfRange
			| Code::UnmatchedClosingBracket
			| Code::MismatchedClosingBracket
	)
}

/// Marks `start..end` as invalid in `highlights[first..]`, splitting the ranges it overlaps.
fn paint(highlights: &mut Vec<Highlight>, first: usize, start: usize, end: usize) {
	if start >= end {
		return;
	}
	let tail = highlights.split_off(first);
	let mut inserted = false;
	for range in tail {
		if range.end <= start || range.start >= end {
			if !inserted && range.start >= end {
				highlights.push(Highlight { start, end, class: TokenClass::Invalid });
				inserted = true;
			}
			highlights.push(range);
			continue;
		}
		if range.start < start {
			highlights.push(Highlight { end: start, ..range });
		}
		if !inserted {
			highlights.push(Highlight { start, end, class: TokenClass::Invalid });
			inserted = true;
		}
		if range.end > end {
			highlights.push(Highlight { start: end, ..range });
		}
	}
	if !inserted {
		highlights.push(Highlight { start, end, class: TokenClass::Invalid });
	}
}

fn class_of(kind: &TokenKind, previous: Previous) -> Option<TokenClass> {
	Some(match kind {
		TokenKind::Newline | TokenKind::Juxtapose | TokenKind::Eof => return None,
		TokenKind::Ident(_) if previous == Previous::At => TokenClass::Annotation,
		TokenKind::Ident(_) if previous == Previous::DefinitionKeyword => {
			TokenClass::DefinitionName
		}
		TokenKind::Ident(_) => TokenClass::Identifier,
		TokenKind::Keyword(Keyword::True | Keyword::False | Keyword::Nothing) => {
			TokenClass::Constant
		}
		TokenKind::Keyword(_) => TokenClass::Keyword,
		TokenKind::Int(_) | TokenKind::Float(_) => TokenClass::Number,
		TokenKind::Str { .. } => TokenClass::String,
		TokenKind::Symbol(_) => TokenClass::Symbol,
		TokenKind::At => TokenClass::Annotation,
		TokenKind::LParen
		| TokenKind::RParen
		| TokenKind::LBracket
		| TokenKind::RBracket
		| TokenKind::LBrace
		| TokenKind::RBrace => TokenClass::Bracket,
		TokenKind::Comma
		| TokenKind::Semicolon
		| TokenKind::Colon
		| TokenKind::Dot
		| TokenKind::Ellipsis
		| TokenKind::Arrow
		| TokenKind::Assign
		| TokenKind::Pipe => TokenClass::Punctuation,
		_ => TokenClass::Operator,
	})
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::testing::{Lcg, random_iterations};
	use TokenClass as C;

	fn classes(text: &str) -> Vec<(&str, TokenClass)> {
		highlight(text).iter().map(|h| (&text[h.start..h.end], h.class)).collect()
	}

	/// The class of every byte, `None` for unhighlighted ones.
	fn byte_classes(highlights: &[Highlight], length: usize) -> Vec<Option<TokenClass>> {
		let mut bytes = vec![None; length];
		for highlight in highlights {
			for byte in &mut bytes[highlight.start..highlight.end] {
				*byte = Some(highlight.class);
			}
		}
		bytes
	}

	fn by_lines(text: &str) -> Vec<Highlight> {
		let mut state = LineState::new();
		let mut highlights = Vec::new();
		let mut offset = 0;
		for line in text.split_inclusive('\n') {
			let mut line_highlights = Vec::new();
			state = highlight_line(line, &state, &mut line_highlights);
			highlights.extend(line_highlights.into_iter().map(|h| Highlight {
				start: h.start + offset,
				end: h.end + offset,
				..h
			}));
			offset += line.len();
		}
		highlights
	}

	#[test]
	fn classifies_tokens() {
		assert_eq!(
			classes("layer F(x) -> y { # c\n  @hidden y = x .* 2 + :a' }"),
			[
				("layer", C::Keyword),
				("F", C::DefinitionName),
				("(", C::Bracket),
				("x", C::Identifier),
				(")", C::Bracket),
				("->", C::Punctuation),
				("y", C::Identifier),
				("{", C::Bracket),
				("# c", C::Comment),
				("@", C::Annotation),
				("hidden", C::Annotation),
				("y", C::Identifier),
				("=", C::Punctuation),
				("x", C::Identifier),
				(".*", C::Operator),
				("2", C::Number),
				("+", C::Operator),
				(":a", C::Symbol),
				("'", C::Operator),
				("}", C::Bracket),
			]
		);
		assert_eq!(
			classes("true \"s\" 1.5"),
			[("true", C::Constant), ("\"s\"", C::String), ("1.5", C::Number)]
		);
	}

	#[test]
	fn marks_lexical_errors() {
		assert_eq!(
			classes("a $ b"),
			[("a", C::Identifier), ("$", C::Invalid), ("b", C::Identifier)]
		);
		assert_eq!(
			classes("\"a\\qb\""),
			[("\"a", C::String), ("\\q", C::Invalid), ("b\"", C::String)]
		);
		// unclosed brackets are not marked while typing
		assert_eq!(classes("f("), [("f", C::Identifier), ("(", C::Bracket)]);
	}

	#[test]
	fn continues_strings_and_brackets_over_lines_3_2() {
		for text in ["x = \"\"\"a\nb\"\"\" (y\n:z) {u\n:v}", "s = \"a\\\nb\""] {
			assert_eq!(
				byte_classes(&by_lines(text), text.len()),
				byte_classes(&highlight(text), text.len()),
				"{text:?}"
			);
		}
		// in `(` the line break continues after the operand `y`, so `:` is a range; in `{` it
		// ends the statement and `:v` is a symbol
		let text = "(y\n:z) {u\n:v}";
		assert_eq!(classes(text)[2], (":", C::Punctuation));
		assert_eq!(classes(text)[7], (":v", C::Symbol));
	}

	const PIECES: &[&str] = &[
		"x", "α", "2", "2C", "1.5", "1_", "\"", "\"\"\"", "\\", "\\u{", ":", ":a", "'", "(", ")",
		"[", "]", "{", "}", ",", ".", "...", "->", "-", "=", ".*", "⊙", "&", "|", "#", "\n", "\r",
		"\r\n", " ", "end", "true", "layer", "@", "\u{feff}", "$",
	];

	#[test]
	fn random_lines_highlight_like_the_whole_text() {
		let mut rng = Lcg::new(0x4119_4119);
		for _ in 0..random_iterations(5_000) {
			let count = rng.below(32);
			let text: String = (0..count).filter_map(|_| rng.pick(PIECES).copied()).collect();
			let whole = byte_classes(&highlight(&text), text.len());
			let lines = by_lines(&text);
			assert!(lines.windows(2).all(|pair| pair[0].end <= pair[1].start), "{text:?}");
			assert_eq!(byte_classes(&lines, text.len()), whole, "{text:?}");
		}
	}
}
