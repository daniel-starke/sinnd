//! Tensor data of the export: constants and initializers in any element type, and the generated
//! weights of `--weights zeros|random` (interop §3.4) with an own deterministic PRNG.
//!
//! `random` draws every tensor from its own stream, seeded by the seed of the options and the
//! member path, so a tensor's data does not depend on the other parameters. `@init` hints: `:zeros`,
//! `:ones`, `:normal` (named `mean`, `std`), `:uniform` (named `low`, `high`); a parameter without
//! hint, or with another one, gets the default, a normal distribution with standard deviation
//! 0.02; a `state` without hint is zeros.

use crate::onnx::{DataType, TensorProto};
use sinnd::statics::Value;
use sinnd::statics::math;

/// Values of a tensor before they are encoded in its element type.
#[derive(Debug, Clone, PartialEq)]
pub(super) enum Values {
	Int(Vec<i64>),
	Float(Vec<f64>),
	Bool(Vec<bool>),
}

impl Values {
	pub(super) fn len(&self) -> usize {
		match self {
			Values::Int(values) => values.len(),
			Values::Float(values) => values.len(),
			Values::Bool(values) => values.len(),
		}
	}
}

pub(super) fn is_float(dtype: DataType) -> bool {
	matches!(dtype, DataType::FLOAT | DataType::FLOAT16 | DataType::BFLOAT16 | DataType::DOUBLE)
}

pub(super) fn is_integer(dtype: DataType) -> bool {
	matches!(
		dtype,
		DataType::INT8
			| DataType::INT16
			| DataType::INT32
			| DataType::INT64
			| DataType::UINT8
			| DataType::UINT16
			| DataType::UINT32
			| DataType::UINT64
	)
}

/// The element types the exporter writes data of.
pub(super) fn is_supported(dtype: DataType) -> bool {
	is_float(dtype) || is_integer(dtype) || dtype == DataType::BOOL
}

/// Converts `f32` to IEEE half precision, rounding to nearest even.
fn f16_bits(value: f32) -> u16 {
	let bits = value.to_bits();
	let sign = ((bits >> 16) & 0x8000) as u16;
	let exponent = ((bits >> 23) & 0xff) as i32;
	let mantissa = bits & 0x007f_ffff;
	if exponent == 0xff {
		// infinity, or NaN with a set quiet bit
		let nan = if mantissa != 0 { 0x0200 } else { 0 };
		return sign | 0x7c00 | nan;
	}
	let unbiased = exponent - 127;
	if unbiased > 15 {
		return sign | 0x7c00;
	}
	if unbiased >= -14 {
		let half_exponent = (unbiased + 15) as u32;
		let rounded = round_shift(mantissa, 13);
		// a mantissa carry moves into the exponent, also up to infinity
		return sign | ((half_exponent << 10) + rounded).min(0x7c00) as u16;
	}
	if unbiased < -25 {
		return sign;
	}
	// subnormal: the implicit bit joins the mantissa
	let full = mantissa | 0x0080_0000;
	let shift = (-14 - unbiased + 13) as u32;
	sign | round_shift(full, shift) as u16
}

/// Converts `f32` to bfloat16, rounding to nearest even.
fn bf16_bits(value: f32) -> u16 {
	let bits = value.to_bits();
	if value.is_nan() {
		return ((bits >> 16) | 0x0040) as u16;
	}
	(((bits as u64) + 0x7fff + u64::from((bits >> 16) & 1)) >> 16) as u16
}

/// `value >> shift`, rounded to nearest even.
fn round_shift(value: u32, shift: u32) -> u32 {
	let kept = value >> shift;
	let remainder = value & ((1 << shift) - 1);
	let half = 1 << (shift - 1);
	if remainder > half || (remainder == half && kept & 1 == 1) { kept + 1 } else { kept }
}

/// Encodes `values` as a tensor of `dtype` with `dims` (little endian `raw_data`). Values are
/// converted like a C cast; bools become 0 and 1.
pub(super) fn tensor(dtype: DataType, dims: Vec<i64>, values: &Values) -> TensorProto {
	let count = values.len();
	let mut raw = Vec::with_capacity(count * 8);
	for index in 0..count {
		let (int, float) = match values {
			Values::Int(items) => {
				let item = items.get(index).copied().unwrap_or(0);
				(item, item as f64)
			}
			Values::Float(items) => {
				let item = items.get(index).copied().unwrap_or(0.0);
				(item as i64, item)
			}
			Values::Bool(items) => {
				let item = i64::from(items.get(index).copied().unwrap_or(false));
				(item, item as f64)
			}
		};
		match dtype {
			DataType::FLOAT => raw.extend_from_slice(&(float as f32).to_le_bytes()),
			DataType::DOUBLE => raw.extend_from_slice(&float.to_le_bytes()),
			DataType::FLOAT16 => raw.extend_from_slice(&f16_bits(float as f32).to_le_bytes()),
			DataType::BFLOAT16 => raw.extend_from_slice(&bf16_bits(float as f32).to_le_bytes()),
			DataType::INT8 | DataType::UINT8 => raw.push(int as u8),
			DataType::INT16 | DataType::UINT16 => {
				raw.extend_from_slice(&(int as u16).to_le_bytes())
			}
			DataType::INT32 | DataType::UINT32 => {
				raw.extend_from_slice(&(int as u32).to_le_bytes())
			}
			DataType::BOOL => raw.push(u8::from(int != 0 || float != 0.0)),
			_ => raw.extend_from_slice(&int.to_le_bytes()),
		}
	}
	TensorProto { dims, data_type: dtype, raw_data: raw, ..TensorProto::default() }
}

/// The bytes of one value of `dtype`.
pub(super) fn width(dtype: DataType) -> usize {
	match dtype {
		DataType::DOUBLE | DataType::INT64 | DataType::UINT64 => 8,
		DataType::FLOAT | DataType::INT32 | DataType::UINT32 => 4,
		DataType::FLOAT16 | DataType::BFLOAT16 | DataType::INT16 | DataType::UINT16 => 2,
		_ => 1,
	}
}

/// A tensor of `dtype` and `dims` filled with zeros, without materializing values.
pub(super) fn zeros(dtype: DataType, dims: Vec<i64>, count: usize) -> TensorProto {
	let raw_data = vec![0; count * width(dtype)];
	TensorProto { dims, data_type: dtype, raw_data, ..TensorProto::default() }
}

/// SplitMix64: a small, fast PRNG that gives the same stream on every platform.
pub(super) struct SplitMix(u64);

impl SplitMix {
	pub(super) fn new(seed: u64) -> Self {
		SplitMix(seed)
	}

	fn next(&mut self) -> u64 {
		self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
		z ^ (z >> 31)
	}

	/// A uniform value in `[0, 1)`.
	fn unit(&mut self) -> f64 {
		(self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
	}

	/// A standard normal value (Box–Muller with the deterministic `log` and `cos`).
	fn normal(&mut self) -> f64 {
		let u = 1.0 - self.unit();
		let v = self.unit();
		(-2.0 * math::log(u)).sqrt() * math::cos(2.0 * std::f64::consts::PI * v)
	}
}

/// 64-bit FNV-1a of a text, to derive the stream of a tensor from its member path.
fn fnv(text: &str) -> u64 {
	text.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
		(hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
	})
}

/// An initializer distribution from an `@init` hint.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Init {
	Zeros,
	Ones,
	Normal { mean: f64, std: f64 },
	Uniform { low: f64, high: f64 },
}

/// Standard deviation of the default initializer.
const DEFAULT_STD: f64 = 0.02;

impl Init {
	/// The initializer of an `@init` hint (its arguments as the graph IR records them), or the
	/// default: normal for a `param`, zeros for a `state`.
	pub(super) fn from_hint(hint: Option<&[(Option<String>, Value)]>, is_state: bool) -> Init {
		let default =
			if is_state { Init::Zeros } else { Init::Normal { mean: 0.0, std: DEFAULT_STD } };
		let Some(args) = hint else { return default };
		let named = |name: &str, fallback: f64| {
			args.iter()
				.find(|(arg, _)| arg.as_deref() == Some(name))
				.and_then(|(_, value)| number(value))
				.unwrap_or(fallback)
		};
		match args.first() {
			Some((None, Value::Symbol(kind))) => match kind.as_str() {
				"zeros" => Init::Zeros,
				"ones" => Init::Ones,
				"normal" => {
					Init::Normal { mean: named("mean", 0.0), std: named("std", DEFAULT_STD) }
				}
				"uniform" => Init::Uniform { low: named("low", -0.05), high: named("high", 0.05) },
				_ => default,
			},
			_ => default,
		}
	}

	/// The data of a tensor with `count` values.
	pub(super) fn generate(self, seed: u64, member_path: &str, count: usize) -> Vec<f64> {
		let mut random = SplitMix::new(seed ^ fnv(member_path));
		(0..count)
			.map(|_| match self {
				Init::Zeros => 0.0,
				Init::Ones => 1.0,
				Init::Normal { mean, std } => mean + std * random.normal(),
				Init::Uniform { low, high } => low + (high - low) * random.unit(),
			})
			.collect()
	}
}

fn number(value: &Value) -> Option<f64> {
	match value {
		Value::Int(int) => int.concrete().map(|int| int as f64),
		Value::Float(float) => float.concrete(),
		_ => None,
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use sinnd::statics::FloatValue;

	#[test]
	fn converts_to_half_precision() {
		assert_eq!(f16_bits(1.0), 0x3c00);
		assert_eq!(f16_bits(-2.0), 0xc000);
		assert_eq!(f16_bits(65504.0), 0x7bff);
		assert_eq!(f16_bits(65520.0), 0x7c00);
		assert_eq!(f16_bits(f32::NEG_INFINITY), 0xfc00);
		assert_eq!(f16_bits(5.960_464_5e-8), 0x0001);
		assert_eq!(f16_bits(0.1), 0x2e66);
		assert_eq!(bf16_bits(1.0), 0x3f80);
		assert_eq!(bf16_bits(0.1), 0x3dcd);
	}

	#[test]
	fn encodes_values_in_the_element_type() {
		let ints = Values::Int(vec![1, -1]);
		assert_eq!(
			tensor(DataType::INT32, vec![2], &ints).raw_data,
			[1, 0, 0, 0, 255, 255, 255, 255]
		);
		let floats = Values::Float(vec![1.0]);
		assert_eq!(tensor(DataType::FLOAT, vec![], &floats).raw_data, 1.0f32.to_le_bytes());
		let bools = Values::Bool(vec![true, false]);
		assert_eq!(tensor(DataType::BOOL, vec![2], &bools).raw_data, [1, 0]);
		assert_eq!(zeros(DataType::FLOAT16, vec![3], 3).raw_data.len(), 6);
	}

	/// interop §3.4: random weights are deterministic per seed and member path
	#[test]
	fn random_weights_are_deterministic_3_4() {
		let init = Init::from_hint(None, false);
		let a = init.generate(0, "embed.weight", 1000);
		assert_eq!(a, init.generate(0, "embed.weight", 1000));
		assert_ne!(a, init.generate(0, "pos", 1000));
		assert_ne!(a, init.generate(1, "embed.weight", 1000));
		let mean = a.iter().sum::<f64>() / 1000.0;
		let std = (a.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / 1000.0).sqrt();
		assert!(mean.abs() < 0.005 && (std - 0.02).abs() < 0.003, "{mean} {std}");
		let hint = [
			(None, Value::Symbol("uniform".to_owned())),
			(Some("high".to_owned()), Value::Float(FloatValue::Concrete(2.0))),
		];
		let uniform = Init::from_hint(Some(&hint), false);
		assert_eq!(uniform, Init::Uniform { low: -0.05, high: 2.0 });
		assert!(uniform.generate(3, "w", 100).iter().all(|x| (-0.05..2.0).contains(x)));
		assert_eq!(Init::from_hint(None, true), Init::Zeros);
	}
}
