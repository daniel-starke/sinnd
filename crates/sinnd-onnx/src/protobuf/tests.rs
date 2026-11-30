//! Tests of the protobuf wire format: canonical encodings from the protobuf documentation,
//! limits and malformed input, and random bytes.

use super::*;

/// A message with one field of every kind the codec supports, for round trips.
#[derive(Default, Debug, PartialEq)]
struct Sample {
	number: i64,
	small: i32,
	signed: i64,
	text: String,
	ratio: f32,
	precise: f64,
	packed: Vec<i64>,
	floats: Vec<f32>,
	doubles: Vec<f64>,
	unsigned: Vec<u64>,
	children: Vec<Sample>,
}

impl Decode for Sample {
	fn merge_field(&mut self, field: Field<'_>) -> Result<(), DecodeError> {
		let field = field.named("Sample", "field");
		match field.number {
			1 => self.number = field.int64()?,
			2 => self.small = field.int32()?,
			3 => self.signed = field.sint64()?,
			4 => self.text = field.string()?,
			5 => self.ratio = field.float()?,
			6 => self.precise = field.double()?,
			7 => field.repeated_int64(&mut self.packed)?,
			8 => field.repeated_float(&mut self.floats)?,
			9 => field.repeated_double(&mut self.doubles)?,
			10 => field.repeated_uint64(&mut self.unsigned)?,
			11 => {
				let mut child = Sample::default();
				child.merge(field.message()?)?;
				self.children.push(child);
			}
			_ => {}
		}
		Ok(())
	}
}

impl Encode for Sample {
	fn encode<S: Sink>(&self, writer: &mut Writer<S>) {
		writer.write_int64(1, self.number);
		writer.write_int32(2, self.small);
		writer.write_sint64(3, self.signed);
		writer.write_string(4, &self.text);
		writer.write_float(5, self.ratio);
		writer.write_double(6, self.precise);
		writer.write_packed_int64(7, &self.packed);
		writer.write_packed_float(8, &self.floats);
		writer.write_packed_double(9, &self.doubles);
		writer.write_packed_uint64(10, &self.unsigned);
		for child in &self.children {
			writer.write_message(11, child);
		}
	}
}

fn encode_with(write: impl FnOnce(&mut Writer<Vec<u8>>)) -> Vec<u8> {
	let mut writer = Writer::new(Vec::new());
	write(&mut writer);
	writer.into_sink()
}

fn error_kind(bytes: &[u8]) -> DecodeErrorKind {
	Sample::decode(bytes).unwrap_err().kind
}

#[test]
fn encodes_documented_examples() {
	// protobuf encoding guide: `150` in field 1, `"testing"` in field 2
	assert_eq!(encode_with(|w| w.write_int64(1, 150)), [0x08, 0x96, 0x01]);
	assert_eq!(
		encode_with(|w| w.write_string(2, "testing")),
		[0x12, 0x07, 0x74, 0x65, 0x73, 0x74, 0x69, 0x6e, 0x67]
	);
	assert_eq!(
		encode_with(|w| w.write_packed_int64(4, &[3, 270, 86942])),
		[0x22, 0x06, 0x03, 0x8e, 0x02, 0x9e, 0xa7, 0x05]
	);
	// negative int32 is sign-extended to ten bytes
	assert_eq!(
		encode_with(|w| w.write_int32(1, -1)),
		[0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]
	);
	assert_eq!(encode_with(|w| w.write_float(1, 1.0)), [0x0d, 0x00, 0x00, 0x80, 0x3f]);
	// field numbers above 15 take a two-byte tag
	assert_eq!(encode_with(|w| w.write_int64(16, 1)), [0x80, 0x01, 0x01]);
	assert!(encode_with(|w| w.write_packed_int64(1, &[])).is_empty());
}

#[test]
fn zigzag_maps_small_magnitudes_to_small_numbers() {
	let pairs = [(0, 0), (-1, 1), (1, 2), (-2, 3), (i64::MAX, u64::MAX - 1), (i64::MIN, u64::MAX)];
	for (signed, encoded) in pairs {
		assert_eq!(zigzag_encode(signed), encoded);
		assert_eq!(zigzag_decode(encoded), signed);
	}
}

#[test]
fn varint_boundaries_round_trip() {
	for value in [0, 1, 127, 128, 16383, 16384, u64::from(u32::MAX), u64::MAX >> 1, u64::MAX] {
		let bytes = encode_with(|w| w.write_uint64(10, value));
		let mut sample = Sample::default();
		sample.merge(Reader::new(&bytes)).unwrap();
		assert_eq!(sample.unsigned, [value]);
		assert_eq!(bytes.len(), 1 + varint_len(value));
	}
}

#[test]
fn messages_round_trip_and_measure_their_size() {
	let leaf = Sample { text: "leaf".into(), packed: vec![-5, 0, i64::MAX], ..Sample::default() };
	let sample = Sample {
		number: i64::MIN,
		small: i32::MIN,
		signed: -77,
		text: "größe ⊙".into(),
		ratio: -0.5,
		precise: 1e-300,
		packed: vec![1, -1],
		floats: vec![1.5, -2.25],
		doubles: vec![0.1],
		unsigned: vec![u64::MAX, 0],
		children: vec![
			Sample { children: vec![leaf], ..Sample::default() },
			Sample { number: 300, ..Sample::default() },
		],
	};
	let bytes = sample.encode_to_vec();
	assert_eq!(bytes.len(), sample.encoded_len());
	assert_eq!(Sample::decode(&bytes).unwrap(), sample);
}

#[test]
fn reads_packed_and_unpacked_repeated_fields() {
	let unpacked = encode_with(|w| {
		w.write_int64(7, 1);
		w.write_int64(7, -2);
		w.write_float(8, 0.5);
		w.write_double(9, 2.0);
	});
	let packed = encode_with(|w| {
		w.write_packed_int64(7, &[1, -2]);
		w.write_packed_float(8, &[0.5]);
		w.write_packed_double(9, &[2.0]);
	});
	assert_eq!(Sample::decode(&unpacked).unwrap(), Sample::decode(&packed).unwrap());
	// a packed list split into two runs concatenates
	let split = encode_with(|w| {
		w.write_packed_int64(7, &[1]);
		w.write_int64(7, -2);
	});
	assert_eq!(Sample::decode(&split).unwrap().packed, [1, -2]);
}

#[test]
fn skips_unknown_fields_and_groups() {
	let bytes = encode_with(|w| {
		w.write_int64(99, 5);
		w.write_fixed32(98, 7);
		w.write_fixed64(97, 7);
		w.write_bytes(96, b"ignored");
		w.write_int64(1, 42);
	});
	// group 50 holding a varint and a nested group 51
	let mut with_groups = vec![0x93, 0x03, 0x08, 0x01, 0x9b, 0x03, 0x9c, 0x03, 0x94, 0x03];
	with_groups.extend_from_slice(&bytes);
	assert_eq!(Sample::decode(&with_groups).unwrap().number, 42);
}

#[test]
fn rejects_malformed_input() {
	assert_eq!(error_kind(&[0x08]), DecodeErrorKind::Truncated);
	assert_eq!(error_kind(&[0x08, 0x80]), DecodeErrorKind::Truncated);
	assert_eq!(error_kind(&[0x22, 0x05, 0x01]), DecodeErrorKind::Truncated);
	assert_eq!(error_kind(&[0x2d, 0x00, 0x00]), DecodeErrorKind::Truncated);
	assert_eq!(
		error_kind(&[0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02]),
		DecodeErrorKind::VarintOverflow
	);
	assert_eq!(
		error_kind(&[0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]),
		DecodeErrorKind::VarintOverflow
	);
	assert_eq!(error_kind(&[0x00, 0x00]), DecodeErrorKind::InvalidFieldNumber(0));
	assert_eq!(error_kind(&[0x0e]), DecodeErrorKind::InvalidWireType(6));
	assert_eq!(error_kind(&[0x0c]), DecodeErrorKind::UnmatchedEndGroup);
	assert_eq!(error_kind(&[0x0b, 0x14]), DecodeErrorKind::UnmatchedEndGroup);
	assert_eq!(error_kind(&[0x0b, 0x08, 0x01]), DecodeErrorKind::Truncated);
	// a length that does not fit into the remaining data or even into usize
	assert_eq!(error_kind(&[0x22, 0xff, 0xff, 0xff, 0xff, 0x0f]), DecodeErrorKind::Truncated);
	// packed fixed-size values must fill whole elements
	assert_eq!(error_kind(&[0x42, 0x03, 0x00, 0x00, 0x00]), DecodeErrorKind::Truncated);
	assert_eq!(
		error_kind(&[0x22, 0x02, 0xc3, 0x28]),
		DecodeErrorKind::InvalidUtf8 { message: "Sample", field: "field" }
	);
	assert_eq!(
		error_kind(&[0x08 | 2, 0x00]),
		DecodeErrorKind::UnexpectedWireType {
			message: "Sample",
			field: "field",
			found: WireType::LengthDelimited
		}
	);
}

#[test]
fn errors_name_the_absolute_offset() {
	// field 11 (message) at offset 0 holding a varint field at offset 2 that ends at offset 4
	let error = Sample::decode(&[0x5a, 0x02, 0x08, 0x80]).unwrap_err();
	assert_eq!(error, DecodeError { offset: 4, kind: DecodeErrorKind::Truncated });
	assert_eq!(error.to_string(), "invalid protobuf data at byte 4: unexpected end of data");
	let error = Sample::decode(&[0x5a, 0x02, 0x00, 0x00]).unwrap_err();
	assert_eq!(error, DecodeError { offset: 2, kind: DecodeErrorKind::InvalidFieldNumber(0) });
}

#[test]
fn limits_nesting() {
	fn nested(depth: usize) -> Vec<u8> {
		let mut bytes = Vec::new();
		for _ in 0..depth {
			let mut outer = vec![0x5a];
			let mut length = bytes.len();
			while length >= 0x80 {
				outer.push((length as u8 & 0x7f) | 0x80);
				length >>= 7;
			}
			outer.push(length as u8);
			outer.extend_from_slice(&bytes);
			bytes = outer;
		}
		bytes
	}
	assert!(Sample::decode(&nested(MAX_NESTING)).is_ok());
	assert_eq!(error_kind(&nested(MAX_NESTING + 1)), DecodeErrorKind::NestingTooDeep);
	// groups count as nesting as well
	let mut groups = vec![0x0b; MAX_NESTING + 1];
	groups.extend(vec![0x0c; MAX_NESTING + 1]);
	assert_eq!(error_kind(&groups), DecodeErrorKind::NestingTooDeep);
}

#[test]
fn random_bytes_never_panic() {
	let iterations =
		std::env::var("RANDOM_ITERATIONS").ok().and_then(|v| v.parse().ok()).unwrap_or(20_000u64);
	let mut state = 0x5EED_u64;
	let mut next = move || {
		state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
		(state >> 33) as u8
	};
	for _ in 0..iterations {
		let length = usize::from(next() % 64);
		// a bias towards small field numbers and wire types the sample knows
		let bytes: Vec<u8> =
			(0..length).map(|_| if next() < 96 { next() % 0x60 } else { next() }).collect();
		if let Ok(sample) = Sample::decode(&bytes) {
			assert_eq!(
				Sample::decode(&sample.encode_to_vec()).map(|s| s.encode_to_vec()),
				Ok(sample.encode_to_vec())
			);
		}
	}
}
