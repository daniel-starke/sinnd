//! A small JSON reader (RFC 8259) for the header of safetensors files: objects keep their keys in
//! file order, numbers keep their text, nesting is limited.

use std::fmt;

/// Deepest nesting of arrays and objects.
const MAX_DEPTH: usize = 64;

/// A JSON value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Json {
	Null,
	Bool(bool),
	/// The number as written.
	Number(String),
	String(String),
	Array(Vec<Json>),
	/// Members in file order; keys may repeat.
	Object(Vec<(String, Json)>),
}

impl Json {
	/// The value of a non-negative integer number that fits into `u64`.
	pub(crate) fn as_u64(&self) -> Option<u64> {
		match self {
			Json::Number(text) => text.parse().ok(),
			_ => None,
		}
	}

	/// The value of the first member called `key` of an object.
	pub(crate) fn get(&self, key: &str) -> Option<&Json> {
		match self {
			Json::Object(members) => members.iter().find(|(k, _)| k == key).map(|(_, v)| v),
			_ => None,
		}
	}
}

/// Why a text is no JSON value, at a byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct JsonError {
	pub offset: usize,
	pub message: &'static str,
}

impl fmt::Display for JsonError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "{} at byte {}", self.message, self.offset)
	}
}

/// Parses `text` as one JSON value, surrounded by optional whitespace.
pub(crate) fn parse(text: &[u8]) -> Result<Json, JsonError> {
	let mut reader = Reader { text, offset: 0 };
	let value = reader.value(0)?;
	reader.whitespace();
	if reader.offset != text.len() {
		return Err(reader.error("unexpected data after the value"));
	}
	Ok(value)
}

struct Reader<'a> {
	text: &'a [u8],
	offset: usize,
}

impl Reader<'_> {
	fn error(&self, message: &'static str) -> JsonError {
		JsonError { offset: self.offset, message }
	}

	fn peek(&self) -> Option<u8> {
		self.text.get(self.offset).copied()
	}

	fn whitespace(&mut self) {
		while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
			self.offset += 1;
		}
	}

	fn expect(&mut self, byte: u8, message: &'static str) -> Result<(), JsonError> {
		if self.peek() != Some(byte) {
			return Err(self.error(message));
		}
		self.offset += 1;
		Ok(())
	}

	fn keyword(&mut self, word: &[u8], value: Json) -> Result<Json, JsonError> {
		if !self.text[self.offset..].starts_with(word) {
			return Err(self.error("invalid value"));
		}
		self.offset += word.len();
		Ok(value)
	}

	fn value(&mut self, depth: usize) -> Result<Json, JsonError> {
		self.whitespace();
		match self.peek() {
			None => Err(self.error("unexpected end of data")),
			Some(b'n') => self.keyword(b"null", Json::Null),
			Some(b't') => self.keyword(b"true", Json::Bool(true)),
			Some(b'f') => self.keyword(b"false", Json::Bool(false)),
			Some(b'"') => Ok(Json::String(self.string()?)),
			Some(b'[') => {
				if depth >= MAX_DEPTH {
					return Err(self.error("nested too deeply"));
				}
				self.offset += 1;
				let mut items = Vec::new();
				self.whitespace();
				if self.peek() == Some(b']') {
					self.offset += 1;
					return Ok(Json::Array(items));
				}
				loop {
					items.push(self.value(depth + 1)?);
					self.whitespace();
					match self.peek() {
						Some(b',') => self.offset += 1,
						Some(b']') => {
							self.offset += 1;
							return Ok(Json::Array(items));
						}
						_ => return Err(self.error("expected `,` or `]`")),
					}
				}
			}
			Some(b'{') => {
				if depth >= MAX_DEPTH {
					return Err(self.error("nested too deeply"));
				}
				self.offset += 1;
				let mut members = Vec::new();
				self.whitespace();
				if self.peek() == Some(b'}') {
					self.offset += 1;
					return Ok(Json::Object(members));
				}
				loop {
					self.whitespace();
					if self.peek() != Some(b'"') {
						return Err(self.error("expected a string key"));
					}
					let key = self.string()?;
					self.whitespace();
					self.expect(b':', "expected `:`")?;
					members.push((key, self.value(depth + 1)?));
					self.whitespace();
					match self.peek() {
						Some(b',') => self.offset += 1,
						Some(b'}') => {
							self.offset += 1;
							return Ok(Json::Object(members));
						}
						_ => return Err(self.error("expected `,` or `}`")),
					}
				}
			}
			Some(b'-' | b'0'..=b'9') => self.number(),
			Some(_) => Err(self.error("invalid value")),
		}
	}

	fn digits(&mut self) -> usize {
		let start = self.offset;
		while matches!(self.peek(), Some(b'0'..=b'9')) {
			self.offset += 1;
		}
		self.offset - start
	}

	fn number(&mut self) -> Result<Json, JsonError> {
		let start = self.offset;
		if self.peek() == Some(b'-') {
			self.offset += 1;
		}
		let first = self.peek();
		let integer = self.digits();
		if integer == 0 || (first == Some(b'0') && integer > 1) {
			return Err(self.error("invalid number"));
		}
		if self.peek() == Some(b'.') {
			self.offset += 1;
			if self.digits() == 0 {
				return Err(self.error("invalid number"));
			}
		}
		if matches!(self.peek(), Some(b'e' | b'E')) {
			self.offset += 1;
			if matches!(self.peek(), Some(b'+' | b'-')) {
				self.offset += 1;
			}
			if self.digits() == 0 {
				return Err(self.error("invalid number"));
			}
		}
		// only ASCII digits and signs were consumed
		let text = String::from_utf8_lossy(&self.text[start..self.offset]).into_owned();
		Ok(Json::Number(text))
	}

	fn hex4(&mut self) -> Result<u32, JsonError> {
		let mut value = 0;
		for _ in 0..4 {
			let digit = match self.peek() {
				Some(byte @ b'0'..=b'9') => byte - b'0',
				Some(byte @ b'a'..=b'f') => byte - b'a' + 10,
				Some(byte @ b'A'..=b'F') => byte - b'A' + 10,
				_ => return Err(self.error("invalid `\\u` escape")),
			};
			value = value * 16 + u32::from(digit);
			self.offset += 1;
		}
		Ok(value)
	}

	fn string(&mut self) -> Result<String, JsonError> {
		self.expect(b'"', "expected a string")?;
		let mut bytes = Vec::new();
		loop {
			let Some(byte) = self.peek() else {
				return Err(self.error("unterminated string"));
			};
			self.offset += 1;
			match byte {
				b'"' => break,
				b'\\' => {
					let Some(escape) = self.peek() else {
						return Err(self.error("unterminated string"));
					};
					self.offset += 1;
					let simple = match escape {
						b'"' => Some(b'"'),
						b'\\' => Some(b'\\'),
						b'/' => Some(b'/'),
						b'b' => Some(0x08),
						b'f' => Some(0x0c),
						b'n' => Some(b'\n'),
						b'r' => Some(b'\r'),
						b't' => Some(b'\t'),
						b'u' => None,
						_ => return Err(self.error("invalid escape")),
					};
					if let Some(simple) = simple {
						bytes.push(simple);
						continue;
					}
					let mut code = self.hex4()?;
					if (0xd800..0xdc00).contains(&code) {
						// a high surrogate needs its low surrogate
						if !self.text[self.offset..].starts_with(b"\\u") {
							return Err(self.error("unpaired surrogate"));
						}
						self.offset += 2;
						let low = self.hex4()?;
						if !(0xdc00..0xe000).contains(&low) {
							return Err(self.error("unpaired surrogate"));
						}
						code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
					}
					let Some(char) = char::from_u32(code) else {
						return Err(self.error("unpaired surrogate"));
					};
					let mut buffer = [0; 4];
					bytes.extend_from_slice(char.encode_utf8(&mut buffer).as_bytes());
				}
				0x00..=0x1f => return Err(self.error("control character in string")),
				_ => bytes.push(byte),
			}
		}
		String::from_utf8(bytes).map_err(|_| self.error("invalid UTF-8 in string"))
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn parses_values() {
		let value = parse(br#" {"a": [1, -2.5e3, true, null], "b\u00e9\ud83d\ude00": "x\ny"} "#)
			.expect("json");
		assert_eq!(
			value,
			Json::Object(vec![
				(
					"a".to_owned(),
					Json::Array(vec![
						Json::Number("1".to_owned()),
						Json::Number("-2.5e3".to_owned()),
						Json::Bool(true),
						Json::Null
					])
				),
				("bé😀".to_owned(), Json::String("x\ny".to_owned())),
			])
		);
		assert_eq!(
			value.get("a").and_then(|a| match a {
				Json::Array(items) => items[0].as_u64(),
				_ => None,
			}),
			Some(1)
		);
	}

	#[test]
	fn rejects_invalid_text() {
		for text in [
			&b""[..],
			b"{",
			b"[1,]",
			b"01",
			b"1.",
			b"\"\\x\"",
			b"\"\\ud800\"",
			b"\"a\nb\"",
			b"{1: 2}",
			b"[] []",
			b"\"\xff\"",
		] {
			assert!(parse(text).is_err(), "{:?}", String::from_utf8_lossy(text));
		}
		let deep = "[".repeat(100) + &"]".repeat(100);
		assert_eq!(parse(deep.as_bytes()).unwrap_err().message, "nested too deeply");
	}
}
