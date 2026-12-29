//! Checkpoint files of `--weights <file>` (interop §3.4): the tensors of a safetensors file or the
//! initializers of an ONNX model, by name. The export looks every `param` and `state` up by its
//! ONNX name (member path or `@onnx_name`).
//!
//! The data is kept as little-endian bytes of its element type. External data of an ONNX model
//! (interop §3.4) is read through the [`ReadRange`] of the app. A file that cannot be read is an
//! error; a tensor whose data cannot be used (external data that cannot be read, an element type
//! the export does not write) is only an error if the export reads it.

mod json;

use crate::external::{self, ReadRange};
use crate::onnx::{DataType, TensorProto};
use crate::protobuf::DecodeError;
use json::Json;
use std::collections::BTreeMap;
use std::fmt;

/// The format of a checkpoint file, from its extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CheckpointFormat {
	/// The initializers of the main graph of an ONNX model.
	Onnx,
	/// A safetensors file.
	Safetensors,
}

impl CheckpointFormat {
	/// The format of a file named `path` (`.onnx`, `.safetensors`, any case).
	pub fn of_path(path: &str) -> Option<CheckpointFormat> {
		let extension = std::path::Path::new(path).extension()?.to_str()?.to_ascii_lowercase();
		match extension.as_str() {
			"onnx" => Some(CheckpointFormat::Onnx),
			"safetensors" => Some(CheckpointFormat::Safetensors),
			_ => None,
		}
	}
}

/// The data of a checkpoint tensor.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorBytes {
	/// Little-endian values of the element type, row-major.
	Raw(Vec<u8>),
	/// The data cannot be used; the reason as message text.
	Unusable(String),
}

/// One tensor of a checkpoint.
#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointTensor {
	/// `DataType::UNDEFINED` for an element type ONNX does not have.
	pub dtype: DataType,
	pub dims: Vec<i64>,
	pub data: TensorBytes,
}

/// The tensors of a checkpoint file by name.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Checkpoint {
	/// The file name for messages.
	pub file: String,
	pub tensors: BTreeMap<String, CheckpointTensor>,
}

/// Why a checkpoint file cannot be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CheckpointError {
	Onnx(DecodeError),
	/// The ONNX model has no graph.
	NoGraph,
	/// Two tensors have the same name.
	DuplicateTensor(String),
	/// The data of a tensor does not match its element type and dims.
	DataSize {
		tensor: String,
		found: usize,
		expected: usize,
	},
	/// A tensor with negative dims or more elements than memory can hold.
	InvalidDims(String),
	/// The header of a safetensors file is broken.
	Header(String),
}

impl fmt::Display for CheckpointError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			CheckpointError::Onnx(error) => write!(f, "{error}"),
			CheckpointError::NoGraph => write!(f, "the ONNX model has no graph"),
			CheckpointError::DuplicateTensor(name) => {
				write!(f, "the tensor `{name}` is defined twice")
			}
			CheckpointError::DataSize { tensor, found, expected } => write!(
				f,
				"the tensor `{tensor}` has {found} bytes of data, its element type and dims need {expected}"
			),
			CheckpointError::InvalidDims(name) => {
				write!(f, "the tensor `{name}` has invalid dims")
			}
			CheckpointError::Header(message) => write!(f, "invalid safetensors header: {message}"),
		}
	}
}

/// Reads a checkpoint file without file access: external data of an ONNX model cannot be used.
///
/// @param[in] file - the file name for messages
/// @param[in] format - the format of the file
/// @param[in] bytes - the content of the file
/// @returns the tensors of the file
pub fn read_checkpoint(
	file: &str,
	format: CheckpointFormat,
	bytes: &[u8],
) -> Result<Checkpoint, CheckpointError> {
	read_checkpoint_with(file, format, bytes, &mut external::no_files)
}

/// Reads a checkpoint file; the external data of an ONNX model is read with `read`, relative to
/// the directory of `file`.
///
/// @param[in] file - the file name, for messages and external data
/// @param[in] format - the format of the file
/// @param[in] bytes - the content of the file
/// @param[in,out] read - reads a byte range of an external data file
/// @returns the tensors of the file
pub fn read_checkpoint_with(
	file: &str,
	format: CheckpointFormat,
	bytes: &[u8],
	read: &mut ReadRange,
) -> Result<Checkpoint, CheckpointError> {
	let tensors = match format {
		CheckpointFormat::Onnx => read_onnx(file, bytes, read)?,
		CheckpointFormat::Safetensors => read_safetensors(bytes)?,
	};
	Ok(Checkpoint { file: file.to_owned(), tensors })
}

/// The bytes of one value of `dtype`; `None` for the types the export does not write.
pub(crate) fn element_width(dtype: DataType) -> Option<usize> {
	Some(match dtype {
		DataType::DOUBLE | DataType::INT64 | DataType::UINT64 => 8,
		DataType::FLOAT | DataType::INT32 | DataType::UINT32 => 4,
		DataType::FLOAT16 | DataType::BFLOAT16 | DataType::INT16 | DataType::UINT16 => 2,
		DataType::INT8 | DataType::UINT8 | DataType::BOOL => 1,
		_ => return None,
	})
}

/// The number of bytes of `dims` values of `width` bytes; `None` for negative dims or overflow.
fn byte_count(dims: &[i64], width: usize) -> Option<usize> {
	dims.iter().try_fold(width, |count, &dim| count.checked_mul(usize::try_from(dim).ok()?))
}

fn insert(
	tensors: &mut BTreeMap<String, CheckpointTensor>,
	name: String,
	tensor: CheckpointTensor,
) -> Result<(), CheckpointError> {
	if tensors.contains_key(&name) {
		return Err(CheckpointError::DuplicateTensor(name));
	}
	tensors.insert(name, tensor);
	Ok(())
}

fn read_onnx(
	file: &str,
	bytes: &[u8],
	read: &mut ReadRange,
) -> Result<BTreeMap<String, CheckpointTensor>, CheckpointError> {
	let model = crate::onnx::decode_model(bytes).map_err(CheckpointError::Onnx)?;
	let graph = model.graph.ok_or(CheckpointError::NoGraph)?;
	let mut tensors = BTreeMap::new();
	for tensor in graph.initializer {
		let data = onnx_data(&tensor, file, read)?;
		let name = tensor.name;
		insert(
			&mut tensors,
			name,
			CheckpointTensor { dtype: tensor.data_type, dims: tensor.dims, data },
		)?;
	}
	Ok(tensors)
}

/// The data of an ONNX tensor as little-endian bytes, from `raw_data`, the typed fields or the
/// external data file.
fn onnx_data(
	tensor: &TensorProto,
	file: &str,
	read: &mut ReadRange,
) -> Result<TensorBytes, CheckpointError> {
	let external = if external::is_external(tensor) {
		match external::load(tensor, file, read) {
			Ok(data) => Some(data),
			Err(reason) => {
				return Ok(TensorBytes::Unusable(format!(
					"its external data cannot be read: {reason}"
				)));
			}
		}
	} else {
		None
	};
	if tensor.segment.is_some() {
		return Ok(TensorBytes::Unusable("it is a segment of a tensor".to_owned()));
	}
	let Some(width) = element_width(tensor.data_type) else {
		return Ok(TensorBytes::Unusable(format!(
			"its element type `{}` is not supported",
			tensor.data_type
		)));
	};
	let expected = byte_count(&tensor.dims, width)
		.ok_or_else(|| CheckpointError::InvalidDims(tensor.name.clone()))?;
	let raw = match external {
		Some(data) => data,
		None if tensor.raw_data.is_empty() => typed_bytes(tensor, width),
		None => tensor.raw_data.clone(),
	};
	if raw.len() != expected {
		return Err(CheckpointError::DataSize {
			tensor: tensor.name.clone(),
			found: raw.len(),
			expected,
		});
	}
	Ok(TensorBytes::Raw(raw))
}

/// The typed data fields of a tensor as little-endian bytes of its element type (onnx.proto:
/// 8- and 16-bit types and bools are stored in `int32_data`, unsigned 32-bit in `uint64_data`).
fn typed_bytes(tensor: &TensorProto, width: usize) -> Vec<u8> {
	let mut raw = Vec::new();
	match tensor.data_type {
		DataType::FLOAT => tensor.float_data.iter().for_each(|v| raw.extend(v.to_le_bytes())),
		DataType::DOUBLE => tensor.double_data.iter().for_each(|v| raw.extend(v.to_le_bytes())),
		DataType::INT64 => tensor.int64_data.iter().for_each(|v| raw.extend(v.to_le_bytes())),
		DataType::UINT32 | DataType::UINT64 => {
			tensor.uint64_data.iter().for_each(|v| raw.extend(&v.to_le_bytes()[..width]))
		}
		_ => tensor.int32_data.iter().for_each(|v| raw.extend(&v.to_le_bytes()[..width])),
	}
	raw
}

/// Largest safetensors header (the limit of the reference implementation).
const MAX_HEADER_BYTES: u64 = 100_000_000;

/// The ONNX element type of a safetensors dtype.
fn safetensors_dtype(name: &str) -> Option<DataType> {
	Some(match name {
		"BOOL" => DataType::BOOL,
		"U8" => DataType::UINT8,
		"I8" => DataType::INT8,
		"U16" => DataType::UINT16,
		"I16" => DataType::INT16,
		"F16" => DataType::FLOAT16,
		"BF16" => DataType::BFLOAT16,
		"U32" => DataType::UINT32,
		"I32" => DataType::INT32,
		"F32" => DataType::FLOAT,
		"U64" => DataType::UINT64,
		"I64" => DataType::INT64,
		"F64" => DataType::DOUBLE,
		_ => return None,
	})
}

/// Reads a safetensors file: an 8-byte little-endian header size, a JSON object that maps tensor
/// names to `dtype`, `shape` and `data_offsets` (relative to the data after the header) and an
/// optional `__metadata__`, then the data.
fn read_safetensors(bytes: &[u8]) -> Result<BTreeMap<String, CheckpointTensor>, CheckpointError> {
	let header_error = |message: &str| CheckpointError::Header(message.to_owned());
	let Some((size, rest)) = bytes.split_first_chunk::<8>() else {
		return Err(header_error("the file is shorter than 8 bytes"));
	};
	let size = u64::from_le_bytes(*size);
	if size > MAX_HEADER_BYTES || size > rest.len() as u64 {
		return Err(header_error("the header size exceeds the file"));
	}
	let (header, data) = rest.split_at(size as usize);
	let header = json::parse(header).map_err(|error| CheckpointError::Header(error.to_string()))?;
	let Json::Object(members) = header else {
		return Err(header_error("the header is no JSON object"));
	};
	let mut tensors = BTreeMap::new();
	for (name, entry) in members {
		if name == "__metadata__" {
			continue;
		}
		let entry_error =
			|what: &str| CheckpointError::Header(format!("the tensor `{name}` {what}"));
		let Some(Json::String(dtype_name)) = entry.get("dtype") else {
			return Err(entry_error("has no `dtype`"));
		};
		let Some(Json::Array(shape)) = entry.get("shape") else {
			return Err(entry_error("has no `shape`"));
		};
		let dims = shape
			.iter()
			.map(|dim| dim.as_u64().and_then(|dim| i64::try_from(dim).ok()))
			.collect::<Option<Vec<i64>>>()
			.ok_or_else(|| entry_error("has an invalid `shape`"))?;
		let offsets = match entry.get("data_offsets") {
			Some(Json::Array(offsets)) => {
				offsets.iter().map(Json::as_u64).collect::<Option<Vec<u64>>>()
			}
			_ => None,
		};
		let Some(&[begin, end]) = offsets.as_deref() else {
			return Err(entry_error("has no valid `data_offsets`"));
		};
		if begin > end || end > data.len() as u64 {
			return Err(entry_error("has `data_offsets` outside the data"));
		}
		let slice = &data[begin as usize..end as usize];
		let tensor = match safetensors_dtype(dtype_name) {
			Some(dtype) => {
				let width = element_width(dtype).unwrap_or(1);
				let expected = byte_count(&dims, width)
					.ok_or_else(|| CheckpointError::InvalidDims(name.clone()))?;
				if slice.len() != expected {
					return Err(CheckpointError::DataSize {
						tensor: name.clone(),
						found: slice.len(),
						expected,
					});
				}
				CheckpointTensor { dtype, dims, data: TensorBytes::Raw(slice.to_vec()) }
			}
			None => CheckpointTensor {
				dtype: DataType::UNDEFINED,
				dims,
				data: TensorBytes::Unusable(format!(
					"its element type `{dtype_name}` is not supported"
				)),
			},
		};
		insert(&mut tensors, name, tensor)?;
	}
	Ok(tensors)
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::onnx::{DataLocation, StringStringEntryProto};

	/// A safetensors file of `(name, dtype, shape, data)` entries, data in order.
	pub(crate) fn safetensors(entries: &[(&str, &str, &[u64], &[u8])]) -> Vec<u8> {
		let mut header = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
		let mut data = Vec::new();
		for (name, dtype, shape, bytes) in entries {
			let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
			header.push_str(&format!(
				",\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
				shape.join(","),
				data.len(),
				data.len() + bytes.len()
			));
			data.extend_from_slice(bytes);
		}
		header.push('}');
		let mut file = (header.len() as u64).to_le_bytes().to_vec();
		file.extend_from_slice(header.as_bytes());
		file.extend_from_slice(&data);
		file
	}

	#[test]
	fn reads_safetensors_3_4() {
		let one = 1.0f32.to_le_bytes();
		let file = safetensors(&[
			("w", "F32", &[1, 1], &one),
			("e", "F8_E4M3", &[2], &[0, 0]),
			("s", "I64", &[], &7i64.to_le_bytes()),
		]);
		let checkpoint =
			read_checkpoint("c.safetensors", CheckpointFormat::Safetensors, &file).expect("read");
		let w = &checkpoint.tensors["w"];
		assert_eq!((w.dtype, w.dims.as_slice()), (DataType::FLOAT, &[1, 1][..]));
		assert_eq!(w.data, TensorBytes::Raw(one.to_vec()));
		assert!(matches!(checkpoint.tensors["e"].data, TensorBytes::Unusable(_)));
		assert_eq!(checkpoint.tensors["s"].dims, Vec::<i64>::new());
	}

	#[test]
	fn rejects_broken_safetensors() {
		let read = |bytes: &[u8]| read_checkpoint("c", CheckpointFormat::Safetensors, bytes);
		assert!(read(b"1234").is_err());
		assert!(read(&u64::MAX.to_le_bytes()).is_err());
		let mut short = safetensors(&[("w", "F32", &[2], &[0; 8])]);
		short.pop();
		assert!(matches!(read(&short), Err(CheckpointError::Header(_))));
		let wrong = safetensors(&[("w", "F32", &[3], &[0; 8])]);
		assert!(matches!(read(&wrong), Err(CheckpointError::DataSize { .. })));
		let twice = safetensors(&[("w", "U8", &[1], &[0]), ("w", "U8", &[1], &[0])]);
		assert_eq!(read(&twice), Err(CheckpointError::DuplicateTensor("w".to_owned())));
	}

	#[test]
	fn reads_onnx_initializers_3_4() {
		let typed = TensorProto {
			name: "h".to_owned(),
			dims: vec![2],
			data_type: DataType::FLOAT16,
			int32_data: vec![0x3c00, 0xc000],
			..TensorProto::default()
		};
		let external = TensorProto {
			name: "x".to_owned(),
			data_type: DataType::FLOAT,
			data_location: DataLocation::EXTERNAL,
			..TensorProto::default()
		};
		let model = crate::onnx::ModelProto {
			graph: Some(crate::onnx::GraphProto {
				initializer: vec![typed, external],
				..Default::default()
			}),
			..Default::default()
		};
		let bytes = crate::onnx::encode_model(&model);
		let checkpoint = read_checkpoint("c.onnx", CheckpointFormat::Onnx, &bytes).expect("read");
		assert_eq!(checkpoint.tensors["h"].data, TensorBytes::Raw(vec![0x00, 0x3c, 0x00, 0xc0]));
		assert!(matches!(checkpoint.tensors["x"].data, TensorBytes::Unusable(_)));
		// with file access, external data is read relative to the checkpoint
		let mut model = model;
		let x = &mut model.graph.as_mut().expect("graph").initializer[1];
		x.dims = vec![2];
		x.external_data = [("location", "w/x.data"), ("offset", "4")]
			.map(|(key, value)| StringStringEntryProto { key: key.into(), value: value.into() })
			.to_vec();
		let bytes = crate::onnx::encode_model(&model);
		let mut requests = Vec::new();
		let mut read = |path: &str, offset: u64, length: u64| {
			requests.push((std::path::PathBuf::from(path), offset, length));
			Ok(vec![7; length as usize])
		};
		let checkpoint =
			read_checkpoint_with("dir/c.onnx", CheckpointFormat::Onnx, &bytes, &mut read)
				.expect("read");
		assert_eq!(checkpoint.tensors["x"].data, TensorBytes::Raw(vec![7; 8]));
		assert_eq!(requests, [(std::path::Path::new("dir").join("w").join("x.data"), 4, 8)]);
		let mut missing = |_: &str, _: u64, _: u64| Err("cannot read x.data".to_owned());
		let checkpoint =
			read_checkpoint_with("c.onnx", CheckpointFormat::Onnx, &bytes, &mut missing)
				.expect("read");
		let TensorBytes::Unusable(reason) = &checkpoint.tensors["x"].data else {
			panic!("external data without file must be unusable");
		};
		assert_eq!(reason, "its external data cannot be read: cannot read x.data");
		assert_eq!(
			CheckpointFormat::of_path("a/B.SafeTensors"),
			Some(CheckpointFormat::Safetensors)
		);
		assert_eq!(CheckpointFormat::of_path("zeros"), None);
	}
}
