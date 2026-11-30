//! Tokens produced by the lexer (spec §3, §8): kinds with their decoded values and the spelling of
//! operators that have a Unicode and an ASCII form (spec §8.4), so formatters can keep it.

use crate::source::Span;
use std::fmt;

/// Spelling of an operator with a Unicode and an ASCII form (spec §8.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Spelling {
	Ascii,
	Unicode,
}

/// Keywords (spec §3.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Keyword {
	Model,
	Layer,
	Op,
	Param,
	State,
	Let,
	Import,
	As,
	If,
	Else,
	Cond,
	For,
	In,
	Scan,
	While,
	Yield,
	Group,
	Assert,
	True,
	False,
	Nothing,
	End,
}

impl Keyword {
	/// All keywords.
	pub const ALL: &'static [Keyword] = &[
		Keyword::Model,
		Keyword::Layer,
		Keyword::Op,
		Keyword::Param,
		Keyword::State,
		Keyword::Let,
		Keyword::Import,
		Keyword::As,
		Keyword::If,
		Keyword::Else,
		Keyword::Cond,
		Keyword::For,
		Keyword::In,
		Keyword::Scan,
		Keyword::While,
		Keyword::Yield,
		Keyword::Group,
		Keyword::Assert,
		Keyword::True,
		Keyword::False,
		Keyword::Nothing,
		Keyword::End,
	];

	/// Returns the keyword as written in source.
	pub fn as_str(self) -> &'static str {
		match self {
			Keyword::Model => "model",
			Keyword::Layer => "layer",
			Keyword::Op => "op",
			Keyword::Param => "param",
			Keyword::State => "state",
			Keyword::Let => "let",
			Keyword::Import => "import",
			Keyword::As => "as",
			Keyword::If => "if",
			Keyword::Else => "else",
			Keyword::Cond => "cond",
			Keyword::For => "for",
			Keyword::In => "in",
			Keyword::Scan => "scan",
			Keyword::While => "while",
			Keyword::Yield => "yield",
			Keyword::Group => "group",
			Keyword::Assert => "assert",
			Keyword::True => "true",
			Keyword::False => "false",
			Keyword::Nothing => "nothing",
			Keyword::End => "end",
		}
	}

	/// Returns the keyword spelled `word`, if any.
	///
	/// @param[in] word - identifier-shaped word
	pub fn from_word(word: &str) -> Option<Keyword> {
		Some(match word {
			"model" => Keyword::Model,
			"layer" => Keyword::Layer,
			"op" => Keyword::Op,
			"param" => Keyword::Param,
			"state" => Keyword::State,
			"let" => Keyword::Let,
			"import" => Keyword::Import,
			"as" => Keyword::As,
			"if" => Keyword::If,
			"else" => Keyword::Else,
			"cond" => Keyword::Cond,
			"for" => Keyword::For,
			"in" => Keyword::In,
			"scan" => Keyword::Scan,
			"while" => Keyword::While,
			"yield" => Keyword::Yield,
			"group" => Keyword::Group,
			"assert" => Keyword::Assert,
			"true" => Keyword::True,
			"false" => Keyword::False,
			"nothing" => Keyword::Nothing,
			"end" => Keyword::End,
			_ => return None,
		})
	}
}

/// Kind of a token, with the decoded value of literals.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
	/// Identifier, including the lone `_` (spec §3.3).
	Ident(String),
	Keyword(Keyword),
	/// Integer literal; out-of-range literals are reported and lexed as 0.
	Int(i64),
	/// Float literal; out-of-range literals are reported and lexed as 0.
	Float(f64),
	/// String literal with escapes decoded and line breaks normalized to `\n`.
	Str {
		value: String,
		/// `true` for `"""..."""`.
		triple: bool,
	},
	/// Symbol literal `:name`; the value is the name without the `:` (spec §3.5).
	Symbol(String),
	/// End of a statement (spec §3.2). Runs of line breaks give one token.
	Newline,
	/// Zero-width marker between a numeric literal and a directly following identifier or `(`:
	/// numeric juxtaposition `2C` (spec §3.5, precedence level 3 of §8.3).
	Juxtapose,
	LParen,
	RParen,
	LBracket,
	RBracket,
	LBrace,
	RBrace,
	Comma,
	Semicolon,
	/// `:`, both the range operator and the separator of `name: shape`.
	Colon,
	/// `.` (member access).
	Dot,
	/// `...` (variadic, splat, any dims).
	Ellipsis,
	/// `->`
	Arrow,
	/// `@`
	At,
	/// `=`
	Assign,
	/// `|` (type union, spec §5.2).
	Pipe,
	/// `'` (transpose), directly after an operand.
	Transpose,
	Plus,
	Minus,
	Star,
	Slash,
	Percent,
	Caret,
	/// `÷` (floor division).
	FloorDiv,
	/// `√`
	Sqrt,
	/// `!`
	Bang,
	DotPlus,
	DotMinus,
	/// `.*` or `⊙`
	DotStar(Spelling),
	DotSlash,
	DotCaret,
	EqEq,
	/// `!=` or `≠`
	NotEq(Spelling),
	Less,
	/// `<=` or `≤`
	LessEq(Spelling),
	Greater,
	/// `>=` or `≥`
	GreaterEq(Spelling),
	DotEqEq,
	/// `.!=` or `.≠`
	DotNotEq(Spelling),
	DotLess,
	/// `.<=` or `.≤`
	DotLessEq(Spelling),
	DotGreater,
	/// `.>=` or `.≥`
	DotGreaterEq(Spelling),
	AndAnd,
	OrOr,
	/// `.&`
	DotAnd,
	/// `.|`
	DotOr,
	Eof,
}

impl TokenKind {
	/// Returns `true` if the token ends an operand, so that a following `:` is the range operator
	/// (spec §3.5) and a directly following `'` is a transpose.
	pub fn ends_operand(&self) -> bool {
		matches!(
			self,
			TokenKind::Ident(_)
				| TokenKind::Int(_)
				| TokenKind::Float(_)
				| TokenKind::Str { .. }
				| TokenKind::Symbol(_)
				| TokenKind::RParen
				| TokenKind::RBracket
				| TokenKind::Transpose
				| TokenKind::Ellipsis
				| TokenKind::Keyword(
					Keyword::True | Keyword::False | Keyword::Nothing | Keyword::End
				)
		)
	}

	/// Returns `true` if a line ending with this token continues on the next line (spec §3.2): a
	/// binary operator, a comma, `=`, `->` or `|`.
	pub fn continues_line(&self) -> bool {
		matches!(
			self,
			TokenKind::Comma
				| TokenKind::Colon
				| TokenKind::Arrow
				| TokenKind::Assign
				| TokenKind::Pipe
				| TokenKind::Plus
				| TokenKind::Minus
				| TokenKind::Star
				| TokenKind::Slash
				| TokenKind::Percent
				| TokenKind::Caret
				| TokenKind::FloorDiv
				| TokenKind::DotPlus
				| TokenKind::DotMinus
				| TokenKind::DotStar(_)
				| TokenKind::DotSlash
				| TokenKind::DotCaret
				| TokenKind::EqEq
				| TokenKind::NotEq(_)
				| TokenKind::Less
				| TokenKind::LessEq(_)
				| TokenKind::Greater
				| TokenKind::GreaterEq(_)
				| TokenKind::DotEqEq
				| TokenKind::DotNotEq(_)
				| TokenKind::DotLess
				| TokenKind::DotLessEq(_)
				| TokenKind::DotGreater
				| TokenKind::DotGreaterEq(_)
				| TokenKind::AndAnd
				| TokenKind::OrOr
				| TokenKind::DotAnd
				| TokenKind::DotOr
		)
	}

	/// Returns the fixed spelling of punctuation and operator tokens, `None` for the others.
	pub fn punctuation(&self) -> Option<&'static str> {
		use Spelling::{Ascii, Unicode};
		Some(match self {
			TokenKind::LParen => "(",
			TokenKind::RParen => ")",
			TokenKind::LBracket => "[",
			TokenKind::RBracket => "]",
			TokenKind::LBrace => "{",
			TokenKind::RBrace => "}",
			TokenKind::Comma => ",",
			TokenKind::Semicolon => ";",
			TokenKind::Colon => ":",
			TokenKind::Dot => ".",
			TokenKind::Ellipsis => "...",
			TokenKind::Arrow => "->",
			TokenKind::At => "@",
			TokenKind::Assign => "=",
			TokenKind::Pipe => "|",
			TokenKind::Transpose => "'",
			TokenKind::Plus => "+",
			TokenKind::Minus => "-",
			TokenKind::Star => "*",
			TokenKind::Slash => "/",
			TokenKind::Percent => "%",
			TokenKind::Caret => "^",
			TokenKind::FloorDiv => "÷",
			TokenKind::Sqrt => "√",
			TokenKind::Bang => "!",
			TokenKind::DotPlus => ".+",
			TokenKind::DotMinus => ".-",
			TokenKind::DotStar(Ascii) => ".*",
			TokenKind::DotStar(Unicode) => "⊙",
			TokenKind::DotSlash => "./",
			TokenKind::DotCaret => ".^",
			TokenKind::EqEq => "==",
			TokenKind::NotEq(Ascii) => "!=",
			TokenKind::NotEq(Unicode) => "≠",
			TokenKind::Less => "<",
			TokenKind::LessEq(Ascii) => "<=",
			TokenKind::LessEq(Unicode) => "≤",
			TokenKind::Greater => ">",
			TokenKind::GreaterEq(Ascii) => ">=",
			TokenKind::GreaterEq(Unicode) => "≥",
			TokenKind::DotEqEq => ".==",
			TokenKind::DotNotEq(Ascii) => ".!=",
			TokenKind::DotNotEq(Unicode) => ".≠",
			TokenKind::DotLess => ".<",
			TokenKind::DotLessEq(Ascii) => ".<=",
			TokenKind::DotLessEq(Unicode) => ".≤",
			TokenKind::DotGreater => ".>",
			TokenKind::DotGreaterEq(Ascii) => ".>=",
			TokenKind::DotGreaterEq(Unicode) => ".≥",
			TokenKind::AndAnd => "&&",
			TokenKind::OrOr => "||",
			TokenKind::DotAnd => ".&",
			TokenKind::DotOr => ".|",
			_ => return None,
		})
	}

	/// Returns all punctuation and operator tokens except `'`, which the lexer handles by context.
	pub fn all_punctuation() -> Vec<TokenKind> {
		use Spelling::{Ascii, Unicode};
		vec![
			TokenKind::LParen,
			TokenKind::RParen,
			TokenKind::LBracket,
			TokenKind::RBracket,
			TokenKind::LBrace,
			TokenKind::RBrace,
			TokenKind::Comma,
			TokenKind::Semicolon,
			TokenKind::Colon,
			TokenKind::Dot,
			TokenKind::Ellipsis,
			TokenKind::Arrow,
			TokenKind::At,
			TokenKind::Assign,
			TokenKind::Pipe,
			TokenKind::Plus,
			TokenKind::Minus,
			TokenKind::Star,
			TokenKind::Slash,
			TokenKind::Percent,
			TokenKind::Caret,
			TokenKind::FloorDiv,
			TokenKind::Sqrt,
			TokenKind::Bang,
			TokenKind::DotPlus,
			TokenKind::DotMinus,
			TokenKind::DotStar(Ascii),
			TokenKind::DotStar(Unicode),
			TokenKind::DotSlash,
			TokenKind::DotCaret,
			TokenKind::EqEq,
			TokenKind::NotEq(Ascii),
			TokenKind::NotEq(Unicode),
			TokenKind::Less,
			TokenKind::LessEq(Ascii),
			TokenKind::LessEq(Unicode),
			TokenKind::Greater,
			TokenKind::GreaterEq(Ascii),
			TokenKind::GreaterEq(Unicode),
			TokenKind::DotEqEq,
			TokenKind::DotNotEq(Ascii),
			TokenKind::DotNotEq(Unicode),
			TokenKind::DotLess,
			TokenKind::DotLessEq(Ascii),
			TokenKind::DotLessEq(Unicode),
			TokenKind::DotGreater,
			TokenKind::DotGreaterEq(Ascii),
			TokenKind::DotGreaterEq(Unicode),
			TokenKind::AndAnd,
			TokenKind::OrOr,
			TokenKind::DotAnd,
			TokenKind::DotOr,
		]
	}
}

impl fmt::Display for TokenKind {
	/// Describes the token for messages, e.g. `` `+` ``, `identifier `x``, `end of file`.
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		if let Some(text) = self.punctuation() {
			return write!(f, "`{text}`");
		}
		match self {
			TokenKind::Ident(name) => write!(f, "identifier `{name}`"),
			TokenKind::Keyword(keyword) => write!(f, "keyword `{}`", keyword.as_str()),
			TokenKind::Int(_) => f.write_str("integer literal"),
			TokenKind::Float(_) => f.write_str("float literal"),
			TokenKind::Str { .. } => f.write_str("string literal"),
			TokenKind::Symbol(name) => write!(f, "symbol `:{name}`"),
			TokenKind::Newline => f.write_str("line break"),
			TokenKind::Juxtapose => f.write_str("numeric juxtaposition"),
			_ => f.write_str("end of file"),
		}
	}
}

/// A token with its source span.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
	pub kind: TokenKind,
	pub span: Span,
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn keywords_round_trip_3_4() {
		assert_eq!(Keyword::ALL.len(), 22);
		for keyword in Keyword::ALL {
			assert_eq!(Keyword::from_word(keyword.as_str()), Some(*keyword));
		}
		assert_eq!(Keyword::from_word("int"), None);
	}

	#[test]
	fn every_punctuation_has_a_spelling() {
		let all = TokenKind::all_punctuation();
		for kind in &all {
			assert!(kind.punctuation().is_some(), "{kind:?}");
		}
		let mut spellings: Vec<_> = all.iter().filter_map(TokenKind::punctuation).collect();
		spellings.sort_unstable();
		spellings.dedup();
		assert_eq!(spellings.len(), all.len());
	}

	#[test]
	fn describes_tokens() {
		assert_eq!(TokenKind::DotStar(Spelling::Unicode).to_string(), "`⊙`");
		assert_eq!(TokenKind::Ident("x".into()).to_string(), "identifier `x`");
		assert_eq!(TokenKind::Eof.to_string(), "end of file");
	}
}
