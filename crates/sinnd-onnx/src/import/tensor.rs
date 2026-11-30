//! Values of ONNX tensors for the import: the data of constants and small initializers, read from
//! `raw_data` (little endian) or the typed fields, as integers, floats or bools. SiNND has no
//! weight values (spec §1.2), so the importer only reads tensors it folds into static values or
//! writes as `const(...)` (interop §5.1); larger tensors and data in external files are not read.

use crate::onnx::{DataLocation, DataType, TensorProto};

/// Most values of a tensor the importer reads.
pub(crate) const MAX_READ_VALUES: usize = 1 << 16;

/// The values of a tensor, flat in row-major order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Elements {
	Int(Vec<i64>),
	Float(Vec<f64>),
	Bool(Vec<bool>),
}

impl Elements {
	pub fn len(&self) -> usize {
		match self {
			Elements::Int(values) => values.len(),
			Elements::Float(values) => values.len(),
			Elements::Bool(values) => values.len(),
		}
	}
}

/// A tensor with its dims and values.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TensorData {
	pub dims: Vec<i64>,
	pub elements: Elements,
}

/// The number of elements of `dims`; `None` for negative dims or an overflow.
pub(crate) fn element_count(dims: &[i64]) -> Option<usize> {
	dims.iter().try_fold(1usize, |count, &dim| count.checked_mul(usize::try_from(dim).ok()?))
}

/// Converts IEEE half precision bits to `f32`.
fn f16_value(bits: u16) -> f32 {
	let sign = if bits & 0x8000 != 0 { -1.0f32 } else { 1.0 };
	let exponent = i32::from((bits >> 10) & 0x1f);
	let mantissa = f32::from(bits & 0x03ff);
	match exponent {
		0 => sign * mantissa * 2f32.powi(-24),
		0x1f if mantissa == 0.0 => sign * f32::INFINITY,
		0x1f => f32::NAN,
		_ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
	}
}

fn bf16_value(bits: u16) -> f32 {
	f32::from_bits(u32::from(bits) << 16)
}

/// The shortest decimal that gives `value` back as `f32`, as `f64`: `1e-5f32` is `1e-5`, not
/// `9.99999974737875e-6`, so float attributes print as written.
pub(crate) fn widen(value: f32) -> f64 {
	if !value.is_finite() {
		return f64::from(value);
	}
	// Rust's float formatting is the shortest round-trip form on every platform
	format!("{value}").parse::<f64>().unwrap_or(f64::from(value))
}

/// Reads the values of `tensor`; `None` for external data, unsupported element types, more than
/// [`MAX_READ_VALUES`] values or data that does not match the dims.
pub(crate) fn read(tensor: &TensorProto) -> Option<TensorData> {
	if tensor.data_location == DataLocation::EXTERNAL || tensor.segment.is_some() {
		return None;
	}
	let count = element_count(&tensor.dims)?;
	if count > MAX_READ_VALUES {
		return None;
	}
	let elements = if tensor.raw_data.is_empty() {
		typed(tensor, count)?
	} else {
		raw(tensor.data_type, &tensor.raw_data, count)?
	};
	(elements.len() == count).then(|| TensorData { dims: tensor.dims.clone(), elements })
}

/// Decodes little-endian data of `dtype` of any length (checkpoints, interop §3.4); `None` for
/// unsupported element types or a length that is no multiple of the element width.
pub(crate) fn decode_raw(dtype: DataType, data: &[u8]) -> Option<Elements> {
	let width = crate::checkpoint::element_width(dtype)?;
	raw(dtype, data, data.len() / width)
}

fn words<const N: usize>(raw: &[u8], count: usize) -> Option<Vec<[u8; N]>> {
	if raw.len() != count.checked_mul(N)? {
		return None;
	}
	Some(raw.chunks_exact(N).map(|chunk| chunk.try_into().unwrap_or([0; N])).collect())
}

fn raw(dtype: DataType, raw: &[u8], count: usize) -> Option<Elements> {
	Some(match dtype {
		DataType::FLOAT => Elements::Float(
			words::<4>(raw, count)?.into_iter().map(|w| widen(f32::from_le_bytes(w))).collect(),
		),
		DataType::DOUBLE => {
			Elements::Float(words::<8>(raw, count)?.into_iter().map(f64::from_le_bytes).collect())
		}
		DataType::FLOAT16 => Elements::Float(
			words::<2>(raw, count)?
				.into_iter()
				.map(|w| widen(f16_value(u16::from_le_bytes(w))))
				.collect(),
		),
		DataType::BFLOAT16 => Elements::Float(
			words::<2>(raw, count)?
				.into_iter()
				.map(|w| widen(bf16_value(u16::from_le_bytes(w))))
				.collect(),
		),
		DataType::INT8 => Elements::Int(
			words::<1>(raw, count)?.into_iter().map(|w| i64::from(i8::from_le_bytes(w))).collect(),
		),
		DataType::UINT8 => Elements::Int(
			words::<1>(raw, count)?.into_iter().map(|w| i64::from(u8::from_le_bytes(w))).collect(),
		),
		DataType::INT16 => Elements::Int(
			words::<2>(raw, count)?.into_iter().map(|w| i64::from(i16::from_le_bytes(w))).collect(),
		),
		DataType::UINT16 => Elements::Int(
			words::<2>(raw, count)?.into_iter().map(|w| i64::from(u16::from_le_bytes(w))).collect(),
		),
		DataType::INT32 => Elements::Int(
			words::<4>(raw, count)?.into_iter().map(|w| i64::from(i32::from_le_bytes(w))).collect(),
		),
		DataType::UINT32 => Elements::Int(
			words::<4>(raw, count)?.into_iter().map(|w| i64::from(u32::from_le_bytes(w))).collect(),
		),
		DataType::INT64 => {
			Elements::Int(words::<8>(raw, count)?.into_iter().map(i64::from_le_bytes).collect())
		}
		DataType::UINT64 => Elements::Int(
			words::<8>(raw, count)?
				.into_iter()
				.map(|w| i64::try_from(u64::from_le_bytes(w)).ok())
				.collect::<Option<Vec<_>>>()?,
		),
		DataType::BOOL => {
			Elements::Bool(words::<1>(raw, count)?.into_iter().map(|w| w[0] != 0).collect())
		}
		_ => return None,
	})
}

fn typed(tensor: &TensorProto, count: usize) -> Option<Elements> {
	let int32 = || tensor.int32_data.iter().map(|&v| i64::from(v)).collect::<Vec<_>>();
	Some(match tensor.data_type {
		DataType::FLOAT => Elements::Float(tensor.float_data.iter().map(|&v| widen(v)).collect()),
		DataType::DOUBLE => Elements::Float(tensor.double_data.clone()),
		// onnx.proto: 16-bit floats are stored as their bits in `int32_data`
		DataType::FLOAT16 => {
			Elements::Float(tensor.int32_data.iter().map(|&v| widen(f16_value(v as u16))).collect())
		}
		DataType::BFLOAT16 => Elements::Float(
			tensor.int32_data.iter().map(|&v| widen(bf16_value(v as u16))).collect(),
		),
		DataType::INT8 | DataType::UINT8 | DataType::INT16 | DataType::UINT16 | DataType::INT32 => {
			Elements::Int(int32())
		}
		DataType::INT64 => Elements::Int(tensor.int64_data.clone()),
		DataType::UINT32 | DataType::UINT64 => Elements::Int(
			tensor.uint64_data.iter().map(|&v| i64::try_from(v).ok()).collect::<Option<_>>()?,
		),
		DataType::BOOL => Elements::Bool(tensor.int32_data.iter().map(|&v| v != 0).collect()),
		_ => return None,
	})
	.filter(|elements: &Elements| elements.len() == count)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn reads_raw_and_typed_data() {
		let raw = TensorProto {
			dims: vec![2],
			data_type: DataType::INT64,
			raw_data: [3i64.to_le_bytes(), (-1i64).to_le_bytes()].concat(),
			..TensorProto::default()
		};
		let read_raw = read(&raw).expect("values");
		assert_eq!(read_raw.elements, Elements::Int(vec![3, -1]));
		let typed = TensorProto {
			dims: vec![],
			data_type: DataType::FLOAT,
			float_data: vec![1e-5],
			..TensorProto::default()
		};
		assert_eq!(read(&typed).expect("values").elements, Elements::Float(vec![1e-5]));
		let half = TensorProto {
			dims: vec![1],
			data_type: DataType::FLOAT16,
			raw_data: 0x3c00u16.to_le_bytes().to_vec(),
			..TensorProto::default()
		};
		assert_eq!(read(&half).expect("values").elements, Elements::Float(vec![1.0]));
		let short = TensorProto { dims: vec![3], data_type: DataType::INT64, ..raw };
		assert_eq!(read(&short), None);
	}
}
