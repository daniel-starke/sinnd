//! Lexer: turns SiNND source text into [`Token`]s (spec §3, §8). It resolves the context-dependent
//! rules with the previous token: symbol vs. range `:`, numeric juxtaposition `2C` and transpose
//! `'` (spec §3.5), and decides which line breaks end a statement (spec §3.2) by tracking open
//! brackets. Comments are not tokens; their spans are returned separately for the formatter.

use crate::diag::{Code, Diagnostic, Diagnostics};
use crate::source::{SourceId, Span};
use crate::text::tst::SymbolMap;
use crate::token::{Keyword, Token, TokenKind};
use std::sync::OnceLock;

/// Result of lexing one file.
#[derive(Debug, Clone, PartialEq)]
pub struct Lexed {
	/// Tokens in source order, ending with [`TokenKind::Eof`].
	pub tokens: Vec<Token>,
	/// Spans of all `#` comments, from `#` to the end of the line (without the line break).
	pub comments: Vec<Span>,
}

/// Lexes `text`, the content of file `source`, and reports problems to `diagnostics`. Never fails:
/// invalid input is reported and skipped, so the parser always gets a token list.
///
/// @param[in] source - id of the file, used for the spans
/// @param[in] text - file content; a leading byte order mark is skipped
/// @param[in,out] diagnostics - receives lexical errors
pub fn lex(source: SourceId, text: &str, diagnostics: &mut Diagnostics) -> Lexed {
	let mut lexer = Lexer::new(source, text, diagnostics, false);
	if text.starts_with('\u{feff}') {
		lexer.pos = '\u{feff}'.len_utf8();
	}
	lexer.run();
	for (bracket, span) in std::mem::take(&mut lexer.brackets) {
		lexer.report_unclosed(bracket, span);
	}
	let end = text.len();
	lexer.push(TokenKind::Eof, end, end);
	Lexed { tokens: lexer.tokens, comments: lexer.comments }
}

/// What the lexer carries from one line to the next: the state needed to resume lexing at the
/// start of a line (see [`lex_line`]). Two equal states lex the rest of a text alike, so an
/// incremental lexer may stop re-lexing once the state after a changed line equals the stored one.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct LineState {
	/// Open brackets, outermost first.
	brackets: Vec<Bracket>,
	previous: Previous,
	/// A string that continues on the next line: `Some(true)` for `"""`, `Some(false)` for `"`
	/// with a `\` before the line break.
	open_string: Option<bool>,
	/// Before the first line, where a byte order mark is skipped.
	first_line: bool,
}

impl LineState {
	/// The state at the start of a file.
	pub fn new() -> Self {
		LineState {
			brackets: Vec::new(),
			previous: Previous::Nothing,
			open_string: None,
			first_line: true,
		}
	}

	/// The number of open brackets.
	pub fn bracket_depth(&self) -> usize {
		self.brackets.len()
	}

	/// Returns `true` if the line ends inside a string literal.
	pub fn in_string(&self) -> bool {
		self.open_string.is_some()
	}

	pub(crate) fn previous(&self) -> Previous {
		self.previous
	}
}

impl Default for LineState {
	fn default() -> Self {
		LineState::new()
	}
}

/// Lexes one line, including its line break (`\n`, `\r\n`), as a part of a file that is lexed
/// line by line, starting with [`LineState::new`] for the first line. Spans are offsets into
/// `line`. The tokens are those [`lex`] gives for the whole file with these differences, none of
/// which changes a token's kind: a string spanning lines is split at the line breaks, `Newline`
/// tokens do not look ahead for a `->` line (spec §3.2), unterminated strings and unclosed
/// brackets at the end of the line are not reported (they may continue), and there is no `Eof`.
///
/// @param[in] source - id used for the spans
/// @param[in] line - text of the line
/// @param[in] state - state at the start of the line
/// @param[in,out] diagnostics - receives lexical errors of the line
/// @return tokens of the line and the state at the start of the next line
pub fn lex_line(
	source: SourceId,
	line: &str,
	state: &LineState,
	diagnostics: &mut Diagnostics,
) -> (Lexed, LineState) {
	let mut lexer = Lexer::new(source, line, diagnostics, true);
	lexer.previous = state.previous;
	lexer.brackets = state.brackets.iter().map(|&bracket| (bracket, Span::at(source, 0))).collect();
	if state.first_line && line.starts_with('\u{feff}') {
		lexer.pos = '\u{feff}'.len_utf8();
	}
	if let Some(triple) = state.open_string {
		lexer.string_body(0, triple);
	}
	lexer.run();
	let next = LineState {
		brackets: lexer.brackets.iter().map(|&(bracket, _)| bracket).collect(),
		previous: lexer.previous,
		open_string: lexer.open_string,
		first_line: false,
	};
	(Lexed { tokens: lexer.tokens, comments: lexer.comments }, next)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Bracket {
	Paren,
	Square,
	Brace,
}

impl Bracket {
	fn open(self) -> &'static str {
		match self {
			Bracket::Paren => "(",
			Bracket::Square => "[",
			Bracket::Brace => "{",
		}
	}

	fn close(self) -> &'static str {
		match self {
			Bracket::Paren => ")",
			Bracket::Square => "]",
			Bracket::Brace => "}",
		}
	}
}

/// What the context-dependent rules need to know about the previous token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Previous {
	/// No token yet.
	Nothing,
	Newline,
	/// A token after which a line break does not end the statement (spec §3.2).
	ContinuesLine,
	/// A token after which `:` is the range operator and `'` a transpose (spec §3.5).
	EndsOperand,
	/// `@`, before the name of an annotation.
	At,
	/// `op`, `layer` or `model`, before the name of a definition.
	DefinitionKeyword,
	Other,
}

impl Previous {
	pub(crate) fn of(kind: &TokenKind) -> Previous {
		match kind {
			TokenKind::Newline => Previous::Newline,
			TokenKind::At => Previous::At,
			TokenKind::Keyword(Keyword::Op | Keyword::Layer | Keyword::Model) => {
				Previous::DefinitionKeyword
			}
			_ if kind.continues_line() => Previous::ContinuesLine,
			_ if kind.ends_operand() => Previous::EndsOperand,
			_ => Previous::Other,
		}
	}
}

/// The punctuation and operator spellings, built once.
fn punctuation() -> &'static SymbolMap<TokenKind> {
	static PUNCTUATION: OnceLock<SymbolMap<TokenKind>> = OnceLock::new();
	PUNCTUATION.get_or_init(|| {
		let mut punctuation = SymbolMap::new();
		for kind in TokenKind::all_punctuation() {
			if let Some(spelling) = kind.punctuation() {
				punctuation.add(spelling, kind);
			}
		}
		punctuation
	})
}

const ESCAPE_HELP: &str = "valid escapes are `\\\\`, `\\'`, `\\\"`, `\\a`, `\\b`, `\\f`, `\\n`, \
	`\\r`, `\\t`, `\\v`, `\\0`, `\\xHH`, `\\uXXXX`, `\\u{H...}`, `\\UXXXXXXXX` and `\\` before a \
	line break";

struct Lexer<'a> {
	source: SourceId,
	text: &'a str,
	pos: usize,
	tokens: Vec<Token>,
	comments: Vec<Span>,
	/// Open brackets with the span of their opening token.
	brackets: Vec<(Bracket, Span)>,
	/// Offset of the next token after trivia and whether it is `->`, see `line_break`.
	arrow_lookahead: Option<(usize, bool)>,
	previous: Previous,
	/// End offset of the previous token in `text`, for the adjacency of `'`.
	previous_end: Option<usize>,
	/// Lexing one line for [`lex_line`].
	line_mode: bool,
	/// A string that continues after the end of the line, see [`LineState`].
	open_string: Option<bool>,
	diagnostics: &'a mut Diagnostics,
}

impl<'a> Lexer<'a> {
	fn new(
		source: SourceId,
		text: &'a str,
		diagnostics: &'a mut Diagnostics,
		line_mode: bool,
	) -> Self {
		Lexer {
			source,
			text,
			pos: 0,
			// about one token per four bytes in typical files
			tokens: Vec::with_capacity(text.len() / 4 + 1),
			comments: Vec::new(),
			brackets: Vec::new(),
			arrow_lookahead: None,
			previous: Previous::Nothing,
			previous_end: None,
			line_mode,
			open_string: None,
			diagnostics,
		}
	}
}

impl Lexer<'_> {
	fn run(&mut self) {
		let bytes = self.text.as_bytes();
		while let Some(&byte) = bytes.get(self.pos) {
			let start = self.pos;
			match byte {
				b' ' | b'\t' => self.pos += 1,
				// a `\r\n` line break is one token that starts at the `\r`, so diagnostics at the
				// end of a line point at the same column for LF and CRLF input
				b'\r' if bytes.get(self.pos + 1) == Some(&b'\n') => {
					self.pos += 2;
					self.line_break(start, self.pos);
				}
				b'\n' => {
					self.pos += 1;
					self.line_break(start, self.pos);
				}
				b'#' => self.comment(),
				b'"' => self.string(),
				b'0'..=b'9' => self.number(),
				b'\'' => self.transpose(),
				b':' if self.symbol() => {}
				b'a'..=b'z' | b'A'..=b'Z' | b'_' => self.word(),
				_ => {
					let Some(ch) = self.peek_char(0) else { return };
					if is_identifier_start(ch) {
						self.word();
					} else {
						self.punctuation_or_invalid(ch);
					}
				}
			}
		}
	}

	fn peek_char(&self, skip: usize) -> Option<char> {
		self.text.get(self.pos..)?.chars().nth(skip)
	}

	fn rest(&self) -> &str {
		self.text.get(self.pos..).unwrap_or("")
	}

	fn span(&self, start: usize, end: usize) -> Span {
		Span::new(self.source, start, end)
	}

	fn push(&mut self, kind: TokenKind, start: usize, end: usize) {
		let span = self.span(start, end);
		self.previous = Previous::of(&kind);
		self.previous_end = Some(end);
		self.tokens.push(Token { kind, span });
	}

	fn report(&mut self, diagnostic: Diagnostic) {
		self.diagnostics.push(diagnostic);
	}

	fn previous_ends_operand(&self) -> bool {
		self.previous == Previous::EndsOperand
	}

	/// Spec §3.2: a line break ends a statement unless it is inside `(`/`[`, follows a token that
	/// continues the line, or the next non-blank line starts with `->` (definition header).
	/// Line breaks at the start of the file and runs of them give no extra token.
	fn line_break(&mut self, start: usize, end: usize) {
		if matches!(self.brackets.last(), Some((Bracket::Paren | Bracket::Square, _))) {
			return;
		}
		if matches!(self.previous, Previous::Nothing | Previous::Newline | Previous::ContinuesLine)
		{
			return;
		}
		// a line of `lex_line` cannot look ahead; the `->` that follows does not depend on it
		if !self.line_mode && self.next_line_starts_with_arrow() {
			return;
		}
		self.push(TokenKind::Newline, start, end);
	}

	/// Returns `true` if the next token, skipping blanks, line breaks and comments, is `->`. The
	/// answer is cached up to that token, so long runs of comment lines stay linear.
	fn next_line_starts_with_arrow(&mut self) -> bool {
		if let Some((next_token, is_arrow)) = self.arrow_lookahead
			&& self.pos <= next_token
		{
			return is_arrow;
		}
		let mut rest = self.rest();
		loop {
			rest = rest.trim_start_matches([' ', '\t', '\r', '\n']);
			if rest.starts_with('#') {
				rest = rest.find('\n').and_then(|i| rest.get(i..)).unwrap_or("");
			} else {
				let is_arrow = rest.starts_with("->");
				self.arrow_lookahead = Some((self.text.len() - rest.len(), is_arrow));
				return is_arrow;
			}
		}
	}

	fn comment(&mut self) {
		let start = self.pos;
		let length = self.rest().find('\n').unwrap_or(self.rest().len());
		self.pos += length;
		let mut end = self.pos;
		if self.text.as_bytes().get(end.wrapping_sub(1)) == Some(&b'\r') && end > start {
			end -= 1;
		}
		self.comments.push(self.span(start, end));
	}

	fn word(&mut self) {
		let start = self.pos;
		self.pos += identifier_length(self.rest());
		let word = self.text.get(start..self.pos).unwrap_or("");
		let kind = match Keyword::from_word(word) {
			Some(keyword) => TokenKind::Keyword(keyword),
			None => TokenKind::Ident(word.to_owned()),
		};
		self.push(kind, start, self.pos);
	}

	/// Returns the identifier (not keyword) that starts `offset` bytes ahead, if any.
	fn identifier_at(&self, offset: usize) -> Option<&str> {
		let rest = self.rest().get(offset..)?;
		if !rest.chars().next().is_some_and(is_identifier_start) {
			return None;
		}
		let length = identifier_length(rest);
		let word = rest.get(..length)?;
		Keyword::from_word(word).is_none().then_some(word)
	}

	/// Spec §3.5: `:` directly followed by an identifier is a symbol where an operand is expected.
	/// Keywords are not identifiers, so `:end` stays `:` `end`. Returns `false` if the `:` is not a
	/// symbol, leaving it to the punctuation rule.
	fn symbol(&mut self) -> bool {
		if self.previous_ends_operand() {
			return false;
		}
		let Some(name) = self.identifier_at(1).map(str::to_owned) else { return false };
		let start = self.pos;
		self.pos += 1 + name.len();
		self.push(TokenKind::Symbol(name), start, self.pos);
		true
	}

	fn transpose(&mut self) {
		let start = self.pos;
		self.pos += 1;
		let adjacent = self.previous_end == Some(start);
		if adjacent && self.previous_ends_operand() {
			self.push(TokenKind::Transpose, start, self.pos);
		} else {
			self.report(
				Diagnostic::new(
					Code::MisplacedTranspose,
					self.span(start, self.pos),
					"`'` must directly follow an operand",
				)
				.with_help("`'` is the transpose operator (`x'`); strings use `\"`"),
			);
		}
	}

	/// Consumes `[0-9_]*`.
	fn digits(&mut self) {
		let length = self
			.rest()
			.bytes()
			.position(|b| !(b.is_ascii_digit() || b == b'_'))
			.unwrap_or(self.rest().len());
		self.pos += length;
	}

	/// Spec §3.5: integers `1_000`, floats with digits on both sides of `.` and/or an exponent.
	/// `2.*x` is `2 .* x`, and `2e` without exponent digits is `2` juxtaposed with `e`.
	fn number(&mut self) {
		let start = self.pos;
		self.digits();
		let mut is_float = false;
		let bytes = self.rest().as_bytes();
		if bytes.first() == Some(&b'.') && bytes.get(1).is_some_and(u8::is_ascii_digit) {
			self.pos += 1;
			self.digits();
			is_float = true;
		}
		let bytes = self.rest().as_bytes();
		if matches!(bytes.first(), Some(b'e' | b'E')) {
			let sign = usize::from(matches!(bytes.get(1), Some(b'+' | b'-')));
			if bytes.get(1 + sign).is_some_and(u8::is_ascii_digit) {
				self.pos += 1 + sign;
				self.digits();
				is_float = true;
			}
		}
		let literal = self.text.get(start..self.pos).unwrap_or("");
		let span = self.span(start, self.pos);
		let bytes = literal.as_bytes();
		let separator_ok = bytes.iter().enumerate().all(|(i, &b)| {
			b != b'_'
				|| (i > 0
					&& bytes.get(i - 1).is_some_and(u8::is_ascii_digit)
					&& bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
		});
		if !separator_ok {
			self.report(
				Diagnostic::new(
					Code::InvalidDigitSeparator,
					span,
					format!("misplaced digit separator `_` in `{literal}`"),
				)
				.with_help("`_` must stand between two digits, as in `1_000`"),
			);
		}
		let without_separators;
		let digits = if literal.contains('_') {
			without_separators = literal.replace('_', "");
			without_separators.as_str()
		} else {
			literal
		};
		let kind = if is_float {
			match digits.parse::<f64>() {
				Ok(value) if value.is_finite() => TokenKind::Float(value),
				_ => {
					self.report(Diagnostic::new(
						Code::FloatOutOfRange,
						span,
						format!("float literal `{literal}` is out of range"),
					));
					TokenKind::Float(0.0)
				}
			}
		} else {
			match digits.parse::<i64>() {
				Ok(value) => TokenKind::Int(value),
				Err(_) => {
					self.report(
						Diagnostic::new(
							Code::IntegerTooLarge,
							span,
							format!("integer literal `{literal}` does not fit into 64 bits"),
						)
						.with_note(format!("the largest integer is {}", i64::MAX)),
					);
					TokenKind::Int(0)
				}
			}
		};
		self.push(kind, start, self.pos);
		// spec §3.5: numeric juxtaposition needs an identifier or `(` directly after the literal
		if self.identifier_at(0).is_some() || self.rest().starts_with('(') {
			self.push(TokenKind::Juxtapose, self.pos, self.pos);
		}
	}

	fn string(&mut self) {
		let start = self.pos;
		let triple = self.rest().starts_with("\"\"\"");
		self.pos += if triple { 3 } else { 1 };
		self.string_body(start, triple);
	}

	/// Lexes a string from after its opening quotes at `start` (or from the start of a line of
	/// [`lex_line`] that continues a string) to its end and pushes the token.
	fn string_body(&mut self, start: usize, triple: bool) {
		let quote_length = if triple { 3 } else { 1 };
		let mut value = String::new();
		loop {
			let Some(ch) = self.peek_char(0) else {
				if self.line_mode {
					// the string may continue on the next line
					if triple || self.text.ends_with('\n') {
						self.open_string = Some(triple);
						break;
					}
				}
				let quotes = if triple { "\"\"\"" } else { "\"" };
				self.report(
					Diagnostic::new(
						Code::UnterminatedString,
						self.span(start, start + quote_length),
						"unterminated string literal",
					)
					.with_help(format!("add the closing `{quotes}`")),
				);
				break;
			};
			match ch {
				'"' if !triple => {
					self.pos += 1;
					break;
				}
				'"' if self.rest().starts_with("\"\"\"") => {
					self.pos += 3;
					break;
				}
				'\n' | '\r' if !triple && (ch == '\n' || self.peek_char(1) == Some('\n')) => {
					self.report(
						Diagnostic::new(
							Code::UnterminatedString,
							self.span(start, start + 1),
							"unterminated string literal",
						)
						.with_note("a `\"...\"` string ends on the same line")
						.with_help(
							"add the closing `\"`, or use `\"\"\"...\"\"\"` for text over several lines",
						),
					);
					break;
				}
				'\r' if self.peek_char(1) == Some('\n') => {
					self.pos += 2;
					value.push('\n');
				}
				'\r' => {
					self.invalid_character(ch);
				}
				'\\' => self.escape(&mut value),
				_ => {
					// copy the run up to the next quote, escape or line break at once
					let rest = self.rest();
					let length = rest
						.bytes()
						.position(|b| matches!(b, b'"' | b'\\' | b'\r' | b'\n'))
						.unwrap_or(rest.len())
						.max(ch.len_utf8());
					value.push_str(rest.get(..length).unwrap_or(""));
					self.pos += length;
				}
			}
		}
		self.push(TokenKind::Str { value, triple }, start, self.pos);
	}

	/// Decodes one `\` escape (Python's set plus `\u{H...}`) and appends it to `value`.
	fn escape(&mut self, value: &mut String) {
		let start = self.pos;
		self.pos += 1;
		let Some(ch) = self.peek_char(0) else { return };
		self.pos += ch.len_utf8();
		let simple = match ch {
			'\n' => return,
			'\r' if self.peek_char(0) == Some('\n') => {
				self.pos += 1;
				return;
			}
			'\\' => Some('\\'),
			'\'' => Some('\''),
			'"' => Some('"'),
			'a' => Some('\u{7}'),
			'b' => Some('\u{8}'),
			'f' => Some('\u{c}'),
			'n' => Some('\n'),
			'r' => Some('\r'),
			't' => Some('\t'),
			'v' => Some('\u{b}'),
			'0' if !self.peek_char(0).is_some_and(|c| c.is_ascii_digit()) => Some('\0'),
			_ => None,
		};
		if let Some(decoded) = simple {
			value.push(decoded);
			return;
		}
		let code_point = match ch {
			'x' => self.hex_digits(2),
			'U' => self.hex_digits(8),
			'u' if self.peek_char(0) == Some('{') => {
				self.pos += 1;
				let length = self.rest().bytes().take_while(u8::is_ascii_hexdigit).count();
				let digits = if (1..=6).contains(&length) { self.hex_digits(length) } else { None };
				if length > 6 {
					self.pos += length;
				}
				let closed = self.peek_char(0) == Some('}');
				if closed {
					self.pos += 1;
				}
				digits.filter(|_| closed)
			}
			'u' => self.hex_digits(4),
			_ => None,
		};
		let escape = self.text.get(start..self.pos).unwrap_or("\\").to_owned();
		let span = self.span(start, self.pos);
		match code_point.map(char::from_u32) {
			Some(Some(decoded)) => value.push(decoded),
			Some(None) => self.report(
				Diagnostic::new(
					Code::InvalidEscape,
					span,
					format!("invalid escape sequence `{escape}`"),
				)
				.with_note("the code point is not a Unicode scalar value"),
			),
			None => {
				let diagnostic = Diagnostic::new(
					Code::InvalidEscape,
					span,
					format!("invalid escape sequence `{escape}`"),
				);
				let diagnostic = if ch == '0' {
					diagnostic.with_note("octal escapes are not supported").with_help("use `\\xHH`")
				} else {
					diagnostic.with_help(ESCAPE_HELP)
				};
				self.report(diagnostic);
			}
		}
	}

	/// Consumes exactly `count` hex digits and returns their value, or consumes the hex digits
	/// present and returns `None` if there are fewer.
	fn hex_digits(&mut self, count: usize) -> Option<u32> {
		let length = self.rest().bytes().take(count).take_while(u8::is_ascii_hexdigit).count();
		let value =
			self.rest().get(..length).and_then(|digits| u32::from_str_radix(digits, 16).ok());
		self.pos += length;
		if length < count {
			return None;
		}
		value
	}

	fn punctuation_or_invalid(&mut self, ch: char) {
		let start = self.pos;
		let Some((length, kind)) = punctuation().find(self.rest().as_bytes()) else {
			self.invalid_character(ch);
			return;
		};
		self.pos += length;
		let span = self.span(start, self.pos);
		match kind {
			TokenKind::LParen => self.brackets.push((Bracket::Paren, span)),
			TokenKind::LBracket => self.brackets.push((Bracket::Square, span)),
			TokenKind::LBrace => self.brackets.push((Bracket::Brace, span)),
			TokenKind::RParen => self.close(Bracket::Paren, span),
			TokenKind::RBracket => self.close(Bracket::Square, span),
			TokenKind::RBrace => self.close(Bracket::Brace, span),
			_ => {}
		}
		self.push(kind, start, self.pos);
	}

	/// Closes the innermost bracket. If it is of another kind, but an outer one matches, the inner
	/// ones are reported as unclosed. If none matches, an innermost `(` or `[` is closed anyway, so
	/// one typo gives one error, while an innermost `{` stays open.
	fn close(&mut self, bracket: Bracket, span: Span) {
		let Some(&(innermost, innermost_span)) = self.brackets.last() else {
			self.report(Diagnostic::new(
				Code::UnmatchedClosingBracket,
				span,
				format!("unmatched closing `{}`", bracket.close()),
			));
			return;
		};
		if innermost == bracket {
			self.brackets.pop();
		} else if let Some(index) = self.brackets.iter().rposition(|&(open, _)| open == bracket) {
			for (open, open_span) in self.brackets.split_off(index + 1) {
				self.report_unclosed(open, open_span);
			}
			self.brackets.pop();
		} else if innermost == Bracket::Brace {
			// a stray `)` or `]` in a block is more likely extra than a typo for `}`
			self.report(Diagnostic::new(
				Code::UnmatchedClosingBracket,
				span,
				format!("unmatched closing `{}`", bracket.close()),
			));
		} else {
			self.brackets.pop();
			self.report(
				Diagnostic::new(
					Code::MismatchedClosingBracket,
					span,
					format!("closing `{}` does not match `{}`", bracket.close(), innermost.open()),
				)
				.with_label(innermost_span, "opened here")
				.with_help(format!("use `{}`", innermost.close())),
			);
		}
	}

	fn report_unclosed(&mut self, bracket: Bracket, span: Span) {
		self.report(
			Diagnostic::new(Code::UnclosedBracket, span, format!("unclosed `{}`", bracket.open()))
				.with_help(format!("add the closing `{}`", bracket.close())),
		);
	}

	fn invalid_character(&mut self, ch: char) {
		let start = self.pos;
		self.pos += ch.len_utf8();
		let message = if ch.is_control() || ch.is_whitespace() || ch == '\u{feff}' {
			format!("invalid character U+{:04X}", u32::from(ch))
		} else {
			format!("invalid character `{ch}`")
		};
		let mut diagnostic =
			Diagnostic::new(Code::InvalidCharacter, self.span(start, self.pos), message);
		if let Some(help) = lookalike_help(ch) {
			diagnostic = diagnostic.with_help(help);
		}
		self.report(diagnostic);
	}
}

/// The length of the identifier characters at the start of `text`.
fn identifier_length(text: &str) -> usize {
	let ascii =
		text.bytes().position(|b| !(b.is_ascii_alphanumeric() || b == b'_')).unwrap_or(text.len());
	match text.as_bytes().get(ascii) {
		Some(&b) if b >= 0x80 => {
			let rest = text.get(ascii..).unwrap_or("");
			ascii
				+ rest
					.char_indices()
					.find(|&(_, c)| !is_identifier_continue(c))
					.map_or(rest.len(), |(i, _)| i)
		}
		_ => ascii,
	}
}

/// Spec §3.3: identifiers start with a letter (`char::is_alphabetic`) or `_`.
fn is_identifier_start(ch: char) -> bool {
	ch == '_' || ch.is_alphabetic()
}

/// Spec §3.3: identifiers continue with letters, digits (also subscripts such as `₀`) or `_`.
fn is_identifier_continue(ch: char) -> bool {
	ch == '_' || ch.is_alphanumeric()
}

/// Suggests the SiNND spelling for characters that are often typed or pasted by mistake.
fn lookalike_help(ch: char) -> Option<&'static str> {
	Some(match ch {
		'\u{2212}' | '\u{2013}' | '\u{2014}' => "use `-`",
		'×' | '·' | '⋅' | '∗' => {
			"use `*` for matrix multiplication or `.*` (`⊙`) for elementwise multiplication"
		}
		'“' | '”' | '„' => "strings use `\"`",
		'‘' | '’' => "strings use `\"`; `'` is the transpose operator",
		'…' => "use `...`",
		'→' => "use `->`",
		'&' => "use `&&` for static values or `.&` for tensors",
		'~' => "use `!` for negation",
		'\u{a0}' => "use a normal space",
		'\r' => "line breaks are `\\n` or `\\r\\n`",
		_ => return None,
	})
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::diag::Severity;
	use crate::source::SourceMap;
	use crate::testing::{Lcg, random_iterations};
	use crate::token::Spelling;
	use TokenKind as T;

	fn lex_text(text: &str) -> (Vec<TokenKind>, Vec<Code>) {
		let mut map = SourceMap::new();
		let id = map.add("t.sinnd", text);
		let mut diagnostics = Diagnostics::new();
		let lexed = lex(id, map.text(id), &mut diagnostics);
		let mut kinds: Vec<_> = lexed.tokens.into_iter().map(|t| t.kind).collect();
		assert_eq!(kinds.pop(), Some(T::Eof));
		(kinds, diagnostics.items().iter().map(|d| d.code).collect())
	}

	fn kinds(text: &str) -> Vec<TokenKind> {
		let (kinds, codes) = lex_text(text);
		assert!(codes.is_empty(), "unexpected {codes:?} for {text:?}");
		kinds
	}

	fn codes(text: &str) -> Vec<Code> {
		lex_text(text).1
	}

	fn id(name: &str) -> TokenKind {
		T::Ident(name.to_owned())
	}

	fn sym(name: &str) -> TokenKind {
		T::Symbol(name.to_owned())
	}

	fn kw(keyword: Keyword) -> TokenKind {
		T::Keyword(keyword)
	}

	fn string(value: &str) -> TokenKind {
		T::Str { value: value.to_owned(), triple: false }
	}

	#[test]
	fn identifiers_3_3() {
		assert_eq!(
			kinds("x _ _a a1 α σ Wₒ x₀"),
			[id("x"), id("_"), id("_a"), id("a1"), id("α"), id("σ"), id("Wₒ"), id("x₀")]
		);
	}

	#[test]
	fn keywords_3_4() {
		for keyword in Keyword::ALL {
			assert_eq!(kinds(keyword.as_str()), [kw(*keyword)]);
		}
		assert_eq!(kinds("int ends"), [id("int"), id("ends")]);
	}

	#[test]
	fn integers_and_floats_3_5() {
		assert_eq!(
			kinds("0 42 1_000_000 0042"),
			[T::Int(0), T::Int(42), T::Int(1_000_000), T::Int(42)]
		);
		assert_eq!(
			kinds("0.5 1e-5 3.0 2E+3 1_0.2_5"),
			[T::Float(0.5), T::Float(1e-5), T::Float(3.0), T::Float(2e3), T::Float(10.25)]
		);
		assert_eq!(kinds("9223372036854775807"), [T::Int(i64::MAX)]);
	}

	#[test]
	fn float_needs_digits_on_both_sides_3_5() {
		assert_eq!(kinds("2.*x"), [T::Int(2), T::DotStar(Spelling::Ascii), id("x")]);
		assert_eq!(kinds("3."), [T::Int(3), T::Dot]);
		assert_eq!(kinds(".5"), [T::Dot, T::Int(5)]);
		assert_eq!(kinds("x.0"), [id("x"), T::Dot, T::Int(0)]);
	}

	#[test]
	fn numeric_juxtaposition_3_5() {
		assert_eq!(kinds("2C"), [T::Int(2), T::Juxtapose, id("C")]);
		assert_eq!(kinds("4D"), [T::Int(4), T::Juxtapose, id("D")]);
		assert_eq!(kinds("2(a)"), [T::Int(2), T::Juxtapose, T::LParen, id("a"), T::RParen]);
		assert_eq!(kinds("0.5x"), [T::Float(0.5), T::Juxtapose, id("x")]);
		assert_eq!(kinds("2α"), [T::Int(2), T::Juxtapose, id("α")]);
		// exponent needs a digit, so these are juxtapositions
		assert_eq!(kinds("2e"), [T::Int(2), T::Juxtapose, id("e")]);
		assert_eq!(kinds("2E"), [T::Int(2), T::Juxtapose, id("E")]);
		assert_eq!(kinds("2e3x"), [T::Float(2e3), T::Juxtapose, id("x")]);
		// only directly adjacent, and only identifiers (no keywords)
		assert_eq!(kinds("2 C"), [T::Int(2), id("C")]);
		assert_eq!(kinds("2end"), [T::Int(2), kw(Keyword::End)]);
		assert_eq!(kinds("2[0]"), [T::Int(2), T::LBracket, T::Int(0), T::RBracket]);
	}

	#[test]
	fn symbol_vs_range_3_5() {
		assert_eq!(kinds("mode=:bilinear"), [id("mode"), T::Assign, sym("bilinear")]);
		assert_eq!(kinds("0:L"), [T::Int(0), T::Colon, id("L")]);
		assert_eq!(
			kinds("enum(:a, :b)"),
			[id("enum"), T::LParen, sym("a"), T::Comma, sym("b"), T::RParen]
		);
		assert_eq!(
			kinds("x[:, 1:end]"),
			[
				id("x"),
				T::LBracket,
				T::Colon,
				T::Comma,
				T::Int(1),
				T::Colon,
				kw(Keyword::End),
				T::RBracket
			]
		);
		assert_eq!(kinds("a :b"), [id("a"), T::Colon, id("b")]);
		assert_eq!(kinds("f(x):g"), [id("f"), T::LParen, id("x"), T::RParen, T::Colon, id("g")]);
		assert_eq!(kinds("x == :a"), [id("x"), T::EqEq, sym("a")]);
		assert_eq!(kinds(": a"), [T::Colon, id("a")]);
		assert_eq!(kinds("xs...:s"), [id("xs"), T::Ellipsis, T::Colon, id("s")]);
		assert_eq!(kinds("\"a\":B"), [string("a"), T::Colon, id("B")]);
		// keywords are no symbol names
		assert_eq!(kinds("(:end)"), [T::LParen, T::Colon, kw(Keyword::End), T::RParen]);
		assert_eq!(kinds("(:α)"), [T::LParen, sym("α"), T::RParen]);
	}

	#[test]
	fn transpose_3_5() {
		assert_eq!(kinds("k'"), [id("k"), T::Transpose]);
		assert_eq!(kinds("x''"), [id("x"), T::Transpose, T::Transpose]);
		assert_eq!(
			kinds("f(x)' a[0]'"),
			[
				id("f"),
				T::LParen,
				id("x"),
				T::RParen,
				T::Transpose,
				id("a"),
				T::LBracket,
				T::Int(0),
				T::RBracket,
				T::Transpose
			]
		);
		assert_eq!(codes("x '"), [Code::MisplacedTranspose]);
		assert_eq!(lex_text("'a'"), (vec![id("a"), T::Transpose], vec![Code::MisplacedTranspose]));
		assert_eq!(codes("+'"), [Code::MisplacedTranspose]);
	}

	#[test]
	fn operators_8() {
		use Spelling::{Ascii, Unicode};
		assert_eq!(
			kinds("+ - * / ÷ % ^ ! √"),
			[
				T::Plus,
				T::Minus,
				T::Star,
				T::Slash,
				T::FloorDiv,
				T::Percent,
				T::Caret,
				T::Bang,
				T::Sqrt
			]
		);
		assert_eq!(
			kinds(".+ .- .* ./ .^ ⊙"),
			[
				T::DotPlus,
				T::DotMinus,
				T::DotStar(Ascii),
				T::DotSlash,
				T::DotCaret,
				T::DotStar(Unicode)
			]
		);
		assert_eq!(
			kinds("== != ≠ < <= ≤ > >= ≥"),
			[
				T::EqEq,
				T::NotEq(Ascii),
				T::NotEq(Unicode),
				T::Less,
				T::LessEq(Ascii),
				T::LessEq(Unicode),
				T::Greater,
				T::GreaterEq(Ascii),
				T::GreaterEq(Unicode)
			]
		);
		assert_eq!(
			kinds(".== .!= .≠ .< .<= .≤ .> .>= .≥"),
			[
				T::DotEqEq,
				T::DotNotEq(Ascii),
				T::DotNotEq(Unicode),
				T::DotLess,
				T::DotLessEq(Ascii),
				T::DotLessEq(Unicode),
				T::DotGreater,
				T::DotGreaterEq(Ascii),
				T::DotGreaterEq(Unicode)
			]
		);
		assert_eq!(
			kinds("&& || .& .| | -> = @ ; , ... . :"),
			[
				T::AndAnd,
				T::OrOr,
				T::DotAnd,
				T::DotOr,
				T::Pipe,
				T::Arrow,
				T::Assign,
				T::At,
				T::Semicolon,
				T::Comma,
				T::Ellipsis,
				T::Dot,
				T::Colon
			]
		);
		assert_eq!(
			kinds("a.b x... a.+b a-->b"),
			[
				id("a"),
				T::Dot,
				id("b"),
				id("x"),
				T::Ellipsis,
				id("a"),
				T::DotPlus,
				id("b"),
				id("a"),
				T::Minus,
				T::Arrow,
				id("b")
			]
		);
	}

	#[test]
	fn strings_3_5() {
		assert_eq!(kinds("\"Stem\" \"\""), [string("Stem"), string("")]);
		assert_eq!(
			kinds("\"\"\"multi\nline\"\"\""),
			[T::Str { value: "multi\nline".to_owned(), triple: true }]
		);
		assert_eq!(kinds("\"\"\"\"a\"\"\""), [T::Str { value: "\"a".to_owned(), triple: true }]);
		assert_eq!(
			kinds("\"\"\"a\r\nb\"\"\""),
			[T::Str { value: "a\nb".to_owned(), triple: true }]
		);
		assert_eq!(kinds("\"\"\"\"\"\""), [T::Str { value: String::new(), triple: true }]);
		assert_eq!(kinds("\"a # b\""), [string("a # b")]);
	}

	#[test]
	fn string_escapes_3_5() {
		assert_eq!(
			kinds(r#""\\ \' \" \a \b \f \n \r \t \v \0""#),
			[string("\\ ' \" \u{7} \u{8} \u{c} \n \r \t \u{b} \0")]
		);
		assert_eq!(kinds(r#""\x41é\u{3b1}\U0001F600""#), [string("Aéα😀")]);
		assert_eq!(kinds("\"a\\\nb\" \"c\\\r\nd\""), [string("ab"), string("cd")]);
		assert_eq!(codes(r#""\q""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\x4""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\u12""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\u{}""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\u{1234567}""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\u{12""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\uD800""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\U00110000""#), [Code::InvalidEscape]);
		assert_eq!(codes(r#""\01""#), [Code::InvalidEscape]);
		assert_eq!(codes("\"\\"), [Code::UnterminatedString]);
	}

	#[test]
	fn unterminated_strings_3_5() {
		let (tokens, codes) = lex_text("x = \"abc\ny = 1");
		assert_eq!(codes, [Code::UnterminatedString]);
		assert_eq!(
			tokens,
			[id("x"), T::Assign, string("abc"), T::Newline, id("y"), T::Assign, T::Int(1)]
		);
		assert_eq!(lex_text("\"abc\r\n").1, [Code::UnterminatedString]);
		assert_eq!(lex_text("\"\"\"abc\n").1, [Code::UnterminatedString]);
	}

	#[test]
	fn literal_errors() {
		assert_eq!(codes("9223372036854775808"), [Code::IntegerTooLarge]);
		assert_eq!(codes("1e999"), [Code::FloatOutOfRange]);
		assert_eq!(kinds("1e-999"), [T::Float(0.0)]);
		assert_eq!(codes("1__0"), [Code::InvalidDigitSeparator]);
		assert_eq!(codes("1_"), [Code::InvalidDigitSeparator]);
		assert_eq!(codes("1_.5"), [Code::InvalidDigitSeparator]);
		assert_eq!(codes("1.5_e3"), [Code::InvalidDigitSeparator]);
	}

	#[test]
	fn invalid_characters() {
		assert_eq!(
			codes("$ ? \u{2212} \r x"),
			[
				Code::InvalidCharacter,
				Code::InvalidCharacter,
				Code::InvalidCharacter,
				Code::InvalidCharacter
			]
		);
		assert_eq!(codes("a&b"), [Code::InvalidCharacter]);
		assert_eq!(codes("x\u{feff}"), [Code::InvalidCharacter]);
	}

	#[test]
	fn comments_are_trivia_3_1() {
		let mut map = SourceMap::new();
		let id = map.add("t", "x # one\r\n# two\ny");
		let mut diagnostics = Diagnostics::new();
		let lexed = lex(id, map.text(id), &mut diagnostics);
		let comments: Vec<_> =
			lexed.comments.iter().map(|s| &map.text(id)[s.start..s.end]).collect();
		assert_eq!(comments, ["# one", "# two"]);
		assert_eq!(
			lexed.tokens.iter().map(|t| t.kind.clone()).collect::<Vec<_>>(),
			[self::id("x"), T::Newline, self::id("y"), T::Eof]
		);
	}

	#[test]
	fn newlines_end_statements_3_2() {
		assert_eq!(
			kinds("\n\nx = 1\n\n\ny = 2\n"),
			[id("x"), T::Assign, T::Int(1), T::Newline, id("y"), T::Assign, T::Int(2), T::Newline]
		);
		assert_eq!(kinds("x\r\ny"), [id("x"), T::Newline, id("y")]);
	}

	#[test]
	fn crlf_line_break_spans_from_the_carriage_return() {
		let mut map = SourceMap::new();
		let lf = map.add("lf", "x\ny");
		let crlf = map.add("crlf", "x\r\ny");
		let mut diagnostics = Diagnostics::new();
		let newline_span = |lexed: Lexed| {
			lexed
				.tokens
				.into_iter()
				.find(|t| t.kind == T::Newline)
				.map(|t| (t.span.start, t.span.end))
		};
		assert_eq!(newline_span(lex(lf, map.text(lf), &mut diagnostics)), Some((1, 2)));
		assert_eq!(newline_span(lex(crlf, map.text(crlf), &mut diagnostics)), Some((1, 3)));
	}

	#[test]
	fn newlines_inside_brackets_continue_3_2() {
		assert_eq!(
			kinds("f(a,\nb\n)"),
			[id("f"), T::LParen, id("a"), T::Comma, id("b"), T::RParen]
		);
		assert_eq!(kinds("[N\n, D]"), [T::LBracket, id("N"), T::Comma, id("D"), T::RBracket]);
		// `{` does not suppress line breaks, also inside `(`
		assert_eq!(
			kinds("{\na\nb\n}"),
			[T::LBrace, T::Newline, id("a"), T::Newline, id("b"), T::Newline, T::RBrace]
		);
		assert_eq!(
			kinds("(x {\na\n})"),
			[T::LParen, id("x"), T::LBrace, T::Newline, id("a"), T::Newline, T::RBrace, T::RParen]
		);
	}

	#[test]
	fn trailing_operator_or_comma_continues_3_2() {
		assert_eq!(kinds("a +\nb"), [id("a"), T::Plus, id("b")]);
		assert_eq!(kinds("a .* # comment\n\n  b"), [id("a"), T::DotStar(Spelling::Ascii), id("b")]);
		assert_eq!(
			kinds("scan x in y,\naxis=1"),
			[
				kw(Keyword::Scan),
				id("x"),
				kw(Keyword::In),
				id("y"),
				T::Comma,
				id("axis"),
				T::Assign,
				T::Int(1)
			]
		);
		assert_eq!(kinds("x =\ny"), [id("x"), T::Assign, id("y")]);
		assert_eq!(kinds("int |\nfloat"), [id("int"), T::Pipe, id("float")]);
		assert_eq!(kinds("a ->\nb"), [id("a"), T::Arrow, id("b")]);
		// postfix and prefix operators do not continue the line
		assert_eq!(kinds("a'\nb"), [id("a"), T::Transpose, T::Newline, id("b")]);
		assert_eq!(kinds("a...\nb"), [id("a"), T::Ellipsis, T::Newline, id("b")]);
	}

	#[test]
	fn arrow_line_continues_header_3_2() {
		assert_eq!(
			kinds("layer F(x)\n    -> y {}"),
			[
				kw(Keyword::Layer),
				id("F"),
				T::LParen,
				id("x"),
				T::RParen,
				T::Arrow,
				id("y"),
				T::LBrace,
				T::RBrace
			]
		);
		assert_eq!(
			kinds("F(x)\n\n  # c\n\t-> y"),
			[id("F"), T::LParen, id("x"), T::RParen, T::Arrow, id("y")]
		);
		assert_eq!(kinds("x\n- > y"), [id("x"), T::Newline, T::Minus, T::Greater, id("y")]);
	}

	#[test]
	fn byte_order_mark_is_skipped() {
		assert_eq!(kinds("\u{feff}x"), [id("x")]);
	}

	#[test]
	fn brackets_are_matched() {
		assert_eq!(codes(")"), [Code::UnmatchedClosingBracket]);
		assert_eq!(codes("{ x) }"), [Code::UnmatchedClosingBracket]);
		assert_eq!(codes("f(x]"), [Code::MismatchedClosingBracket]);
		assert_eq!(codes("{ f(x }"), [Code::UnclosedBracket]);
		assert_eq!(codes("(["), [Code::UnclosedBracket, Code::UnclosedBracket]);
		// after the mismatch the `(` counts as closed, so the line break ends the statement
		assert_eq!(
			lex_text("f(x]\ny").0,
			[id("f"), T::LParen, id("x"), T::RBracket, T::Newline, id("y")]
		);
	}

	#[test]
	fn spans_cover_tokens() {
		let mut map = SourceMap::new();
		let text = "let αβ = :sym + 2C'";
		let id = map.add("t", text);
		let mut diagnostics = Diagnostics::new();
		let lexed = lex(id, map.text(id), &mut diagnostics);
		let parts: Vec<_> = lexed.tokens.iter().map(|t| &text[t.span.start..t.span.end]).collect();
		assert_eq!(parts, ["let", "αβ", "=", ":sym", "+", "2", "", "C", "'", ""]);
		assert!(diagnostics.items().is_empty());
	}

	fn check_invariants(text: &str) {
		let mut map = SourceMap::new();
		let id = map.add("r", text);
		let text = map.text(id);
		let mut diagnostics = Diagnostics::with_error_limit(10_000);
		let lexed = lex(id, text, &mut diagnostics);
		let mut previous_end = 0;
		for token in &lexed.tokens {
			assert!(
				token.span.start <= token.span.end && token.span.end <= text.len(),
				"{token:?} in {text:?}"
			);
			assert!(
				text.is_char_boundary(token.span.start) && text.is_char_boundary(token.span.end)
			);
			assert!(token.span.start >= previous_end, "overlapping tokens in {text:?}");
			previous_end = token.span.end;
		}
		assert_eq!(lexed.tokens.last().map(|t| &t.kind), Some(&T::Eof));
		for diagnostic in diagnostics.items() {
			assert_eq!(diagnostic.severity, Severity::Error);
			assert!(diagnostic.span.end <= text.len());
			assert!(text.is_char_boundary(diagnostic.span.start));
			assert!(text.is_char_boundary(diagnostic.span.end));
			let _ = crate::diag::render(&map, diagnostic);
		}
	}

	#[test]
	fn random_bytes_do_not_panic() {
		let mut rng = Lcg::new(0x5eed_1e8e);
		for _ in 0..random_iterations(2_000) {
			let length = rng.below(64);
			let bytes: Vec<u8> = (0..length).map(|_| rng.byte()).collect();
			check_invariants(&String::from_utf8_lossy(&bytes));
		}
	}

	#[test]
	fn random_token_soup_does_not_panic() {
		const PIECES: &[&str] = &[
			"x",
			"_",
			"α",
			"2",
			"2C",
			"1.5",
			"1e",
			"1e-",
			"1_",
			"_0",
			"\"",
			"\"\"\"",
			"\\",
			"\\u{",
			"\\x",
			":",
			":a",
			"'",
			"(",
			")",
			"[",
			"]",
			"{",
			"}",
			",",
			";",
			".",
			"...",
			"->",
			"-",
			">",
			"=",
			"==",
			"!",
			".*",
			"⊙",
			"√",
			"÷",
			"≠",
			".≤",
			"&",
			"&&",
			"|",
			"#",
			"\n",
			"\r",
			"\r\n",
			" ",
			"\t",
			"end",
			"in",
			"@",
			"\u{feff}",
			"\u{2212}",
			"9999999999999999999",
		];
		let mut rng = Lcg::new(0x70_4e45);
		for _ in 0..random_iterations(2_000) {
			let count = rng.below(24);
			let text: String = (0..count).filter_map(|_| rng.pick(PIECES).copied()).collect();
			check_invariants(&text);
		}
	}
}
