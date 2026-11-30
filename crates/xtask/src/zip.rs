//! Minimal ZIP reader: finds an entry through the central directory and returns its stored or
//! deflated contents.

use std::fmt;

/// Why an entry could not be read.
#[derive(Debug)]
pub enum ZipError {
	Truncated,
	NoCentralDirectory,
	Missing(String),
	UnsupportedMethod(u16),
	Inflate(String),
	SizeMismatch(String),
}

impl fmt::Display for ZipError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			ZipError::Truncated => f.write_str("the archive is truncated"),
			ZipError::NoCentralDirectory => f.write_str("the archive has no central directory"),
			ZipError::Missing(name) => write!(f, "the archive has no entry `{name}`"),
			ZipError::UnsupportedMethod(method) => {
				write!(f, "the archive uses compression method {method}")
			}
			ZipError::Inflate(message) => write!(f, "cannot inflate an entry: {message}"),
			ZipError::SizeMismatch(name) => write!(f, "entry `{name}` has the wrong size"),
		}
	}
}

fn u16_at(data: &[u8], offset: usize) -> Result<u16, ZipError> {
	let bytes = data.get(offset..offset + 2).ok_or(ZipError::Truncated)?;
	Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn u32_at(data: &[u8], offset: usize) -> Result<u32, ZipError> {
	let bytes = data.get(offset..offset + 4).ok_or(ZipError::Truncated)?;
	Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

/// Returns the contents of the entry `name` of the archive `data`.
pub fn read_entry(data: &[u8], name: &str) -> Result<Vec<u8>, ZipError> {
	const END_SIGNATURE: u32 = 0x0605_4b50;
	const ENTRY_SIGNATURE: u32 = 0x0201_4b50;
	const LOCAL_SIGNATURE: u32 = 0x0403_4b50;
	let end = (0..data.len().saturating_sub(21))
		.rev()
		.find(|&offset| u32_at(data, offset).is_ok_and(|s| s == END_SIGNATURE))
		.ok_or(ZipError::NoCentralDirectory)?;
	let count = usize::from(u16_at(data, end + 10)?);
	let mut offset = u32_at(data, end + 16)? as usize;
	for _ in 0..count {
		if u32_at(data, offset)? != ENTRY_SIGNATURE {
			return Err(ZipError::NoCentralDirectory);
		}
		let method = u16_at(data, offset + 10)?;
		let compressed = u32_at(data, offset + 20)? as usize;
		let size = u32_at(data, offset + 24)? as usize;
		let name_length = usize::from(u16_at(data, offset + 28)?);
		let extra_length = usize::from(u16_at(data, offset + 30)?);
		let comment_length = usize::from(u16_at(data, offset + 32)?);
		let local = u32_at(data, offset + 42)? as usize;
		let entry_name =
			data.get(offset + 46..offset + 46 + name_length).ok_or(ZipError::Truncated)?;
		offset += 46 + name_length + extra_length + comment_length;
		if entry_name != name.as_bytes() {
			continue;
		}
		if u32_at(data, local)? != LOCAL_SIGNATURE {
			return Err(ZipError::Truncated);
		}
		let local_name_length = usize::from(u16_at(data, local + 26)?);
		let local_extra_length = usize::from(u16_at(data, local + 28)?);
		let start = local + 30 + local_name_length + local_extra_length;
		let raw = data.get(start..start + compressed).ok_or(ZipError::Truncated)?;
		let contents = match method {
			0 => raw.to_vec(),
			8 => miniz_oxide::inflate::decompress_to_vec(raw)
				.map_err(|error| ZipError::Inflate(format!("{:?}", error.status)))?,
			other => return Err(ZipError::UnsupportedMethod(other)),
		};
		if contents.len() != size {
			return Err(ZipError::SizeMismatch(name.to_owned()));
		}
		return Ok(contents);
	}
	Err(ZipError::Missing(name.to_owned()))
}
