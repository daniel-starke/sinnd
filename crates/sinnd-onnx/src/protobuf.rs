//! Protocol Buffers wire format: a bounds-checked reader over a byte slice and a writer that
//! produces the canonical encoding (fields in the order the caller writes them, minimal varints).
//!
//! Only what the ONNX messages need is implemented: varints, zigzag, fixed32/64,
//! length-delimited values and packed repeated scalars. Groups (wire types 3 and 4) are
//! deprecated and never appear in ONNX; the reader skips them like any unknown field.

use std::fmt;

/// Deepest nesting of messages (and groups) the reader accepts, as the default recursion limit
/// of the reference implementation.
pub const MAX_NESTING: usize = 100;

/// Largest valid field number (2^29 - 1).
const MAX_FIELD_NUMBER: u64 = (1 << 29) - 1;

/// Wire type of an encoded field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireType {
	Varint,
	Fixed64,
	LengthDelimited,
	StartGroup,
	EndGroup,
	Fixed32,
}

impl WireType {
	fn from_tag_bits(bits: u64) -> Option<WireType> {
		match bits {
			0 => Some(WireType::Varint),
			1 => Some(WireType::Fixed64),
			2 => Some(WireType::LengthDelimited),
			3 => Some(WireType::StartGroup),
			4 => Some(WireType::EndGroup),
			5 => Some(WireType::Fixed32),
			_ => None,
		}
	}

	fn tag_bits(self) -> u64 {
		match self {
			WireType::Varint => 0,
			WireType::Fixed64 => 1,
			WireType::LengthDelimited => 2,
			WireType::StartGroup => 3,
			WireType::EndGroup => 4,
			WireType::Fixed32 => 5,
		}
	}

	fn name(self) -> &'static str {
		match self {
			WireType::Varint => "varint",
			WireType::Fixed64 => "fixed64",
			WireType::LengthDelimited => "length-delimited",
			WireType::StartGroup => "start group",
			WireType::EndGroup => "end group",
			WireType::Fixed32 => "fixed32",
		}
	}
}

impl fmt::Display for WireType {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.name())
	}
}

/// What went wrong while decoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeErrorKind {
	/// The data ends inside a tag, a value or a length-delimited field.
	Truncated,
	/// A varint is longer than 10 bytes or does not fit into 64 bits.
	VarintOverflow,
	/// A field number of 0 or above 2^29 - 1.
	InvalidFieldNumber(u64),
	/// Wire type 6 or 7.
	InvalidWireType(u64),
	/// An end group tag without a start group, or one with another field number.
	UnmatchedEndGroup,
	/// Messages nested deeper than [`MAX_NESTING`].
	NestingTooDeep,
	/// A known field has a wire type its declared type cannot have.
	UnexpectedWireType { message: &'static str, field: &'static str, found: WireType },
	/// A `string` field is not valid UTF-8.
	InvalidUtf8 { message: &'static str, field: &'static str },
}

/// A decoding error at a byte offset of the input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodeError {
	pub offset: usize,
	pub kind: DecodeErrorKind,
}

impl fmt::Display for DecodeError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(f, "invalid protobuf data at byte {}: ", self.offset)?;
		match &self.kind {
			DecodeErrorKind::Truncated => f.write_str("unexpected end of data"),
			DecodeErrorKind::VarintOverflow => f.write_str("varint exceeds 64 bits"),
			DecodeErrorKind::InvalidFieldNumber(number) => {
				write!(f, "invalid field number {number}")
			}
			DecodeErrorKind::InvalidWireType(bits) => write!(f, "invalid wire type {bits}"),
			DecodeErrorKind::UnmatchedEndGroup => f.write_str("unmatched end group tag"),
			DecodeErrorKind::NestingTooDeep => {
				write!(f, "messages nested deeper than {MAX_NESTING} levels")
			}
			DecodeErrorKind::UnexpectedWireType { message, field, found } => {
				write!(f, "field `{message}.{field}` has unexpected wire type {found}")
			}
			DecodeErrorKind::InvalidUtf8 { message, field } => {
				write!(f, "field `{message}.{field}` is not valid UTF-8")
			}
		}
	}
}

impl std::error::Error for DecodeError {}

/// The value of one decoded field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireValue<'a> {
	Varint(u64),
	Fixed64(u64),
	LengthDelimited(&'a [u8]),
	Fixed32(u32),
}

impl WireValue<'_> {
	fn wire_type(&self) -> WireType {
		match self {
			WireValue::Varint(_) => WireType::Varint,
			WireValue::Fixed64(_) => WireType::Fixed64,
			WireValue::LengthDelimited(_) => WireType::LengthDelimited,
			WireValue::Fixed32(_) => WireType::Fixed32,
		}
	}
}

/// One field read from a message: its number, its value and where the value starts.
#[derive(Clone, Copy, Debug)]
pub struct Field<'a> {
	pub number: u32,
	pub value: WireValue<'a>,
	/// Absolute offset of the value (for a length-delimited value: of its first content byte).
	pub offset: usize,
	/// Nesting depth of the message this field belongs to.
	depth: usize,
	message: &'static str,
	name: &'static str,
}

impl<'a> Field<'a> {
	/// Names the message and field for error messages; the decoders call it before converting.
	pub fn named(mut self, message: &'static str, name: &'static str) -> Self {
		self.message = message;
		self.name = name;
		self
	}

	fn unexpected(&self) -> DecodeError {
		DecodeError {
			offset: self.offset,
			kind: DecodeErrorKind::UnexpectedWireType {
				message: self.message,
				field: self.name,
				found: self.value.wire_type(),
			},
		}
	}

	fn varint(&self) -> Result<u64, DecodeError> {
		match self.value {
			WireValue::Varint(value) => Ok(value),
			_ => Err(self.unexpected()),
		}
	}

	/// `int64` (and enums stored in 64 bits): the varint as two's complement.
	pub fn int64(&self) -> Result<i64, DecodeError> {
		self.varint().map(|value| value as i64)
	}

	/// `sint64` (zigzag).
	pub fn sint64(&self) -> Result<i64, DecodeError> {
		self.varint().map(zigzag_decode)
	}

	/// `uint64`.
	pub fn uint64(&self) -> Result<u64, DecodeError> {
		self.varint()
	}

	/// `int32` and enums: protobuf truncates the 64-bit varint to its low 32 bits.
	pub fn int32(&self) -> Result<i32, DecodeError> {
		self.varint().map(|value| value as u32 as i32)
	}

	/// `float`.
	pub fn float(&self) -> Result<f32, DecodeError> {
		match self.value {
			WireValue::Fixed32(bits) => Ok(f32::from_bits(bits)),
			_ => Err(self.unexpected()),
		}
	}

	/// `double`.
	pub fn double(&self) -> Result<f64, DecodeError> {
		match self.value {
			WireValue::Fixed64(bits) => Ok(f64::from_bits(bits)),
			_ => Err(self.unexpected()),
		}
	}

	/// `bytes`.
	pub fn bytes(&self) -> Result<&'a [u8], DecodeError> {
		match self.value {
			WireValue::LengthDelimited(bytes) => Ok(bytes),
			_ => Err(self.unexpected()),
		}
	}

	/// `string`: the bytes must be valid UTF-8.
	pub fn string(&self) -> Result<String, DecodeError> {
		let bytes = self.bytes()?;
		match std::str::from_utf8(bytes) {
			Ok(text) => Ok(text.to_owned()),
			Err(_) => Err(DecodeError {
				offset: self.offset,
				kind: DecodeErrorKind::InvalidUtf8 { message: self.message, field: self.name },
			}),
		}
	}

	/// A reader over an embedded message, one nesting level deeper.
	pub fn message(&self) -> Result<Reader<'a>, DecodeError> {
		let bytes = self.bytes()?;
		let depth = self.depth + 1;
		if depth > MAX_NESTING {
			return Err(DecodeError { offset: self.offset, kind: DecodeErrorKind::NestingTooDeep });
		}
		Ok(Reader { data: bytes, position: 0, base: self.offset, depth })
	}

	/// Repeated `int64`, packed or not: appends the values to `out`.
	pub fn repeated_int64(&self, out: &mut Vec<i64>) -> Result<(), DecodeError> {
		self.repeated_varints(|value| out.push(value as i64))
	}

	/// Repeated `uint64`, packed or not.
	pub fn repeated_uint64(&self, out: &mut Vec<u64>) -> Result<(), DecodeError> {
		self.repeated_varints(|value| out.push(value))
	}

	/// Repeated `int32`, packed or not.
	pub fn repeated_int32(&self, out: &mut Vec<i32>) -> Result<(), DecodeError> {
		self.repeated_varints(|value| out.push(value as u32 as i32))
	}

	/// Repeated `float`, packed or not.
	pub fn repeated_float(&self, out: &mut Vec<f32>) -> Result<(), DecodeError> {
		match self.value {
			WireValue::Fixed32(bits) => out.push(f32::from_bits(bits)),
			WireValue::LengthDelimited(bytes) => {
				let chunks = bytes.chunks_exact(4);
				if !chunks.remainder().is_empty() {
					return Err(self.truncated_at_end(bytes));
				}
				for chunk in chunks {
					let mut word = [0; 4];
					word.copy_from_slice(chunk);
					out.push(f32::from_le_bytes(word));
				}
			}
			_ => return Err(self.unexpected()),
		}
		Ok(())
	}

	/// Repeated `double`, packed or not.
	pub fn repeated_double(&self, out: &mut Vec<f64>) -> Result<(), DecodeError> {
		match self.value {
			WireValue::Fixed64(bits) => out.push(f64::from_bits(bits)),
			WireValue::LengthDelimited(bytes) => {
				let chunks = bytes.chunks_exact(8);
				if !chunks.remainder().is_empty() {
					return Err(self.truncated_at_end(bytes));
				}
				for chunk in chunks {
					let mut word = [0; 8];
					word.copy_from_slice(chunk);
					out.push(f64::from_le_bytes(word));
				}
			}
			_ => return Err(self.unexpected()),
		}
		Ok(())
	}

	fn truncated_at_end(&self, bytes: &[u8]) -> DecodeError {
		DecodeError {
			offset: self.offset.saturating_add(bytes.len()),
			kind: DecodeErrorKind::Truncated,
		}
	}

	fn repeated_varints(&self, mut push: impl FnMut(u64)) -> Result<(), DecodeError> {
		match self.value {
			WireValue::Varint(value) => push(value),
			WireValue::LengthDelimited(bytes) => {
				let mut position = 0;
				while position < bytes.len() {
					let value = read_varint(bytes, &mut position, self.offset)?;
					push(value);
				}
			}
			_ => return Err(self.unexpected()),
		}
		Ok(())
	}
}

/// Reads a varint at `*position` of `data`; `base` is the absolute offset of `data` for errors.
fn read_varint(data: &[u8], position: &mut usize, base: usize) -> Result<u64, DecodeError> {
	let start = *position;
	let mut value: u64 = 0;
	for index in 0..10 {
		let Some(&byte) = data.get(*position) else {
			return Err(DecodeError {
				offset: base.saturating_add(*position),
				kind: DecodeErrorKind::Truncated,
			});
		};
		*position += 1;
		let payload = u64::from(byte & 0x7f);
		// the tenth byte holds only the highest bit of a 64-bit value
		if index == 9 && payload > 1 {
			break;
		}
		value |= payload << (7 * index);
		if byte & 0x80 == 0 {
			return Ok(value);
		}
	}
	Err(DecodeError { offset: base.saturating_add(start), kind: DecodeErrorKind::VarintOverflow })
}

/// Reads the fields of one message in order.
#[derive(Clone, Debug)]
pub struct Reader<'a> {
	data: &'a [u8],
	position: usize,
	/// Absolute offset of `data[0]` in the outermost input.
	base: usize,
	depth: usize,
}

impl<'a> Reader<'a> {
	/// A reader over a top-level message.
	pub fn new(data: &'a [u8]) -> Self {
		Reader { data, position: 0, base: 0, depth: 0 }
	}

	fn error(&self, at: usize, kind: DecodeErrorKind) -> DecodeError {
		DecodeError { offset: self.base.saturating_add(at), kind }
	}

	fn take(&mut self, count: usize) -> Result<(&'a [u8], usize), DecodeError> {
		let start = self.position;
		let end = start.checked_add(count).filter(|&end| end <= self.data.len());
		let Some(end) = end else {
			return Err(self.error(self.data.len(), DecodeErrorKind::Truncated));
		};
		self.position = end;
		Ok((self.data.get(start..end).unwrap_or_default(), start))
	}

	fn tag(&mut self) -> Result<(u64, WireType), DecodeError> {
		let start = self.position;
		let tag = read_varint(self.data, &mut self.position, self.base)?;
		let number = tag >> 3;
		let Some(wire_type) = WireType::from_tag_bits(tag & 7) else {
			return Err(self.error(start, DecodeErrorKind::InvalidWireType(tag & 7)));
		};
		if number == 0 || number > MAX_FIELD_NUMBER {
			return Err(self.error(start, DecodeErrorKind::InvalidFieldNumber(number)));
		}
		Ok((number, wire_type))
	}

	/// Skips a group up to its end tag; `number` is the field number of its start tag.
	fn skip_group(&mut self, number: u64, start: usize) -> Result<(), DecodeError> {
		let mut open = vec![number];
		while let Some(&innermost) = open.last() {
			if self.depth.saturating_add(open.len()) > MAX_NESTING {
				return Err(self.error(start, DecodeErrorKind::NestingTooDeep));
			}
			if self.position >= self.data.len() {
				return Err(self.error(self.data.len(), DecodeErrorKind::Truncated));
			}
			let tag_start = self.position;
			let (inner, wire_type) = self.tag()?;
			match wire_type {
				WireType::StartGroup => open.push(inner),
				WireType::EndGroup if inner == innermost => {
					open.pop();
				}
				WireType::EndGroup => {
					return Err(self.error(tag_start, DecodeErrorKind::UnmatchedEndGroup));
				}
				other => {
					self.value(other)?;
				}
			}
		}
		Ok(())
	}

	/// Reads the value of a non-group wire type.
	fn value(&mut self, wire_type: WireType) -> Result<(WireValue<'a>, usize), DecodeError> {
		let start = self.position;
		match wire_type {
			WireType::Varint => {
				let value = read_varint(self.data, &mut self.position, self.base)?;
				Ok((WireValue::Varint(value), start))
			}
			WireType::Fixed64 => {
				let (bytes, at) = self.take(8)?;
				let word =
					bytes.try_into().map_err(|_| self.error(at, DecodeErrorKind::Truncated))?;
				Ok((WireValue::Fixed64(u64::from_le_bytes(word)), at))
			}
			WireType::Fixed32 => {
				let (bytes, at) = self.take(4)?;
				let word =
					bytes.try_into().map_err(|_| self.error(at, DecodeErrorKind::Truncated))?;
				Ok((WireValue::Fixed32(u32::from_le_bytes(word)), at))
			}
			WireType::LengthDelimited => {
				let length = read_varint(self.data, &mut self.position, self.base)?;
				let length = usize::try_from(length).unwrap_or(usize::MAX);
				let (bytes, at) = self.take(length)?;
				Ok((WireValue::LengthDelimited(bytes), at))
			}
			// groups are handled by the caller
			WireType::StartGroup | WireType::EndGroup => {
				Err(self.error(start, DecodeErrorKind::UnmatchedEndGroup))
			}
		}
	}

	/// The next field, or `None` at the end of the message. Groups are skipped.
	pub fn next_field(&mut self) -> Result<Option<Field<'a>>, DecodeError> {
		loop {
			if self.position >= self.data.len() {
				return Ok(None);
			}
			let tag_start = self.position;
			let (number, wire_type) = self.tag()?;
			match wire_type {
				WireType::StartGroup => self.skip_group(number, tag_start)?,
				WireType::EndGroup => {
					return Err(self.error(tag_start, DecodeErrorKind::UnmatchedEndGroup));
				}
				_ => {
					let (value, at) = self.value(wire_type)?;
					return Ok(Some(Field {
						// `tag` checked the range
						number: u32::try_from(number).unwrap_or(u32::MAX),
						value,
						offset: self.base.saturating_add(at),
						depth: self.depth,
						message: "",
						name: "",
					}));
				}
			}
		}
	}
}

/// Destination of encoded bytes: a buffer, or a counter that only measures the size.
pub trait Sink {
	fn put(&mut self, bytes: &[u8]);
	fn put_byte(&mut self, byte: u8);

	/// Accounts for `count` bytes without writing them. Returns `false` if the sink stores bytes
	/// and the caller has to write them instead.
	fn skip(&mut self, count: usize) -> bool;
}

impl Sink for Vec<u8> {
	fn put(&mut self, bytes: &[u8]) {
		self.extend_from_slice(bytes);
	}

	fn put_byte(&mut self, byte: u8) {
		self.push(byte);
	}

	fn skip(&mut self, _count: usize) -> bool {
		false
	}
}

/// Counts the bytes an encoding would take.
#[derive(Default)]
pub struct Counter(pub usize);

impl Sink for Counter {
	fn put(&mut self, bytes: &[u8]) {
		self.0 = self.0.saturating_add(bytes.len());
	}

	fn put_byte(&mut self, _byte: u8) {
		self.0 = self.0.saturating_add(1);
	}

	fn skip(&mut self, count: usize) -> bool {
		self.0 = self.0.saturating_add(count);
		true
	}
}

/// A message that can be written in the wire format.
pub trait Encode {
	/// Writes the fields of the message in field number order.
	fn encode<S: Sink>(&self, writer: &mut Writer<S>);

	/// The encoded size in bytes.
	fn encoded_len(&self) -> usize {
		let mut counter = Writer::new(Counter(0));
		self.encode(&mut counter);
		counter.into_sink().0
	}

	/// The encoding as bytes.
	fn encode_to_vec(&self) -> Vec<u8> {
		let mut writer = Writer::new(Vec::with_capacity(self.encoded_len()));
		self.encode(&mut writer);
		writer.into_sink()
	}
}

/// A message that can be read from the wire format. Unknown fields are skipped.
pub trait Decode: Default {
	/// Merges one field into `self`; fields with numbers the message does not know are ignored.
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError>;

	/// Merges all fields of `reader` into `self` (protobuf merge semantics).
	fn merge(&mut self, mut reader: Reader<'_>) -> Result<(), DecodeError> {
		while let Some(field) = reader.next_field()? {
			self.merge_field(field)?;
		}
		Ok(())
	}

	/// Decodes a top-level message.
	fn decode(data: &[u8]) -> Result<Self, DecodeError> {
		let mut message = Self::default();
		message.merge(Reader::new(data))?;
		Ok(message)
	}
}

/// Writes fields in the wire format. The `write_*` methods always write; callers skip default
/// values of optional scalars themselves.
pub struct Writer<S: Sink> {
	sink: S,
}

fn varint_len(value: u64) -> usize {
	let bits = 64 - value.leading_zeros() as usize;
	bits.div_ceil(7).max(1)
}

impl<S: Sink> Writer<S> {
	pub fn new(sink: S) -> Self {
		Writer { sink }
	}

	pub fn into_sink(self) -> S {
		self.sink
	}

	fn varint(&mut self, mut value: u64) {
		while value >= 0x80 {
			self.sink.put_byte((value as u8 & 0x7f) | 0x80);
			value >>= 7;
		}
		self.sink.put_byte(value as u8);
	}

	fn tag(&mut self, number: u32, wire_type: WireType) {
		self.varint((u64::from(number) << 3) | wire_type.tag_bits());
	}

	pub fn write_uint64(&mut self, number: u32, value: u64) {
		self.tag(number, WireType::Varint);
		self.varint(value);
	}

	pub fn write_int64(&mut self, number: u32, value: i64) {
		self.write_uint64(number, value as u64);
	}

	/// `int32` and enums: negative values are sign-extended to 10-byte varints.
	pub fn write_int32(&mut self, number: u32, value: i32) {
		self.write_int64(number, i64::from(value));
	}

	/// `sint64` (zigzag).
	pub fn write_sint64(&mut self, number: u32, value: i64) {
		self.write_uint64(number, zigzag_encode(value));
	}

	pub fn write_float(&mut self, number: u32, value: f32) {
		self.tag(number, WireType::Fixed32);
		self.sink.put(&value.to_le_bytes());
	}

	pub fn write_double(&mut self, number: u32, value: f64) {
		self.tag(number, WireType::Fixed64);
		self.sink.put(&value.to_le_bytes());
	}

	pub fn write_fixed32(&mut self, number: u32, value: u32) {
		self.tag(number, WireType::Fixed32);
		self.sink.put(&value.to_le_bytes());
	}

	pub fn write_fixed64(&mut self, number: u32, value: u64) {
		self.tag(number, WireType::Fixed64);
		self.sink.put(&value.to_le_bytes());
	}

	pub fn write_bytes(&mut self, number: u32, bytes: &[u8]) {
		self.tag(number, WireType::LengthDelimited);
		self.varint(bytes.len() as u64);
		self.sink.put(bytes);
	}

	pub fn write_string(&mut self, number: u32, text: &str) {
		self.write_bytes(number, text.as_bytes());
	}

	/// An embedded message; its size is measured first, so nothing is copied. While measuring,
	/// the message is measured once per level, so the cost grows with the depth, not 2^depth.
	pub fn write_message(&mut self, number: u32, message: &impl Encode) {
		let length = message.encoded_len();
		self.tag(number, WireType::LengthDelimited);
		self.varint(length as u64);
		if !self.sink.skip(length) {
			message.encode(self);
		}
	}

	/// Packed repeated `int64`; nothing for an empty list.
	pub fn write_packed_int64(&mut self, number: u32, values: &[i64]) {
		self.write_packed_varints(number, values.iter().map(|&value| value as u64));
	}

	/// Packed repeated `int32`; negative values are sign-extended.
	pub fn write_packed_int32(&mut self, number: u32, values: &[i32]) {
		self.write_packed_varints(number, values.iter().map(|&value| i64::from(value) as u64));
	}

	/// Packed repeated `uint64`.
	pub fn write_packed_uint64(&mut self, number: u32, values: &[u64]) {
		self.write_packed_varints(number, values.iter().copied());
	}

	fn write_packed_varints(&mut self, number: u32, values: impl Iterator<Item = u64> + Clone) {
		let length: usize = values.clone().map(varint_len).sum();
		if length == 0 {
			return;
		}
		self.tag(number, WireType::LengthDelimited);
		self.varint(length as u64);
		for value in values {
			self.varint(value);
		}
	}

	/// Packed repeated `float`.
	pub fn write_packed_float(&mut self, number: u32, values: &[f32]) {
		if values.is_empty() {
			return;
		}
		self.tag(number, WireType::LengthDelimited);
		self.varint((values.len() as u64).saturating_mul(4));
		for value in values {
			self.sink.put(&value.to_le_bytes());
		}
	}

	/// Packed repeated `double`.
	pub fn write_packed_double(&mut self, number: u32, values: &[f64]) {
		if values.is_empty() {
			return;
		}
		self.tag(number, WireType::LengthDelimited);
		self.varint((values.len() as u64).saturating_mul(8));
		for value in values {
			self.sink.put(&value.to_le_bytes());
		}
	}
}

/// Zigzag encoding of `sint32`/`sint64`: small magnitudes become small varints.
pub fn zigzag_encode(value: i64) -> u64 {
	((value << 1) ^ (value >> 63)) as u64
}

/// Inverse of [`zigzag_encode`].
pub fn zigzag_decode(value: u64) -> i64 {
	((value >> 1) as i64) ^ -((value & 1) as i64)
}

#[cfg(test)]
mod tests;
