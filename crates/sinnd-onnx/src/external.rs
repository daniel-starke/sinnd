//! ONNX external data (interop §3.4): tensor data in a file next to the model instead of in the
//! protobuf message, which keeps models with more than 2 GiB of weights below the protobuf limit.
//! A tensor with `data_location = EXTERNAL` names in `external_data` the `location` of the file (a
//! relative POSIX path from the directory of the model), the byte `offset` (default 0) and the
//! `length` of its little-endian data; other keys (`checksum`) are ignored, as by onnx.
//!
//! [`externalize`] moves the data of large initializers of an exported model into one data file;
//! [`load`] reads the data of one tensor back through a [`ReadRange`] of the app.

use crate::onnx::{AttributeProto, DataLocation, GraphProto, ModelProto, StringStringEntryProto};
use crate::onnx::{NodeProto, TensorProto};

/// Initializers with fewer bytes of data stay in the model (as onnx's `size_threshold`).
pub const MIN_EXTERNAL_BYTES: usize = 1024;
/// Every tensor starts at a multiple of this offset in the data file.
pub const ALIGNMENT: usize = 64;

/// Reads `length` bytes from `offset` of a file named by its path; the error is a message.
pub type ReadRange<'a> = dyn FnMut(&str, u64, u64) -> Result<Vec<u8>, String> + 'a;

/// A `ReadRange` for runs without file access: every read fails.
pub fn no_files(_path: &str, _offset: u64, _length: u64) -> Result<Vec<u8>, String> {
	Err("external data is not available here".to_owned())
}

/// Checks that `location` is a relative POSIX path that stays in the directory of the model (no
/// absolute path, drive, backslash or `..`), as the onnx checker requires.
pub fn check_location(location: &str) -> Result<(), String> {
	if location.is_empty() {
		return Err("the location of external data is empty".to_owned());
	}
	if location.contains(['\\', ':']) || location.starts_with('/') {
		return Err(format!(
			"the location `{location}` of external data must be a relative path with `/` separators"
		));
	}
	if location.split('/').any(|part| part.is_empty() || part == "..") {
		return Err(format!(
			"the location `{location}` of external data must stay in the directory of the model"
		));
	}
	Ok(())
}

/// The path of the external data `location` of the model file `model_path`: `location` in the
/// directory of the model.
pub fn data_path(model_path: &str, location: &str) -> Result<String, String> {
	check_location(location)?;
	if model_path == sinnd_cli::files::STDIO {
		return Err(
			"the model is read from stdin, so its external data has no directory".to_owned()
		);
	}
	let mut path =
		std::path::Path::new(model_path).parent().map(|dir| dir.to_path_buf()).unwrap_or_default();
	for part in location.split('/') {
		path.push(part);
	}
	path.into_os_string()
		.into_string()
		.map_err(|_| "the path of external data is no valid text".to_owned())
}

/// Moves the data of every initializer with at least [`MIN_EXTERNAL_BYTES`] bytes of `raw_data`
/// (of the main graph and of all subgraphs) to the returned data file, aligned to [`ALIGNMENT`],
/// and points the initializer at `location` in it.
///
/// @param[in,out] model - the exported model
/// @param[in] location - the data file, relative to the directory of the model
/// @returns the content of the data file
pub fn externalize(model: &mut ModelProto, location: &str) -> Vec<u8> {
	let mut data = Vec::new();
	if let Some(graph) = &mut model.graph {
		externalize_graph(graph, location, &mut data);
	}
	data
}

fn externalize_graph(graph: &mut GraphProto, location: &str, data: &mut Vec<u8>) {
	for tensor in &mut graph.initializer {
		if tensor.raw_data.len() < MIN_EXTERNAL_BYTES {
			continue;
		}
		data.resize(data.len().next_multiple_of(ALIGNMENT), 0);
		let offset = data.len();
		let raw = std::mem::take(&mut tensor.raw_data);
		data.extend_from_slice(&raw);
		tensor.data_location = DataLocation::EXTERNAL;
		tensor.external_data = vec![
			entry("location", location.to_owned()),
			entry("offset", offset.to_string()),
			entry("length", raw.len().to_string()),
		];
	}
	for node in &mut graph.node {
		for attribute in &mut node.attribute {
			if let Some(subgraph) = &mut attribute.g {
				externalize_graph(subgraph, location, data);
			}
			for subgraph in &mut attribute.graphs {
				externalize_graph(subgraph, location, data);
			}
		}
	}
}

fn entry(key: &str, value: String) -> StringStringEntryProto {
	StringStringEntryProto { key: key.to_owned(), value }
}

/// Whether the data of `tensor` is in an external file.
pub fn is_external(tensor: &TensorProto) -> bool {
	tensor.data_location == DataLocation::EXTERNAL
}

/// Reads the external data of `tensor` of the model file `model_path`. Without `length`, the
/// length is what the element type and dims need.
///
/// @param[in] tensor - a tensor with external data
/// @param[in] model_path - the path of the model file
/// @param[in,out] read - reads a byte range of a file
/// @returns the little-endian data
pub fn load(
	tensor: &TensorProto,
	model_path: &str,
	read: &mut ReadRange,
) -> Result<Vec<u8>, String> {
	let mut location = None;
	let mut offset = 0u64;
	let mut length = None;
	for StringStringEntryProto { key, value } in &tensor.external_data {
		let number = || {
			value
				.parse::<u64>()
				.map_err(|_| format!("the external data `{key}` `{value}` is no byte count"))
		};
		match key.as_str() {
			"location" => location = Some(value.as_str()),
			"offset" => offset = number()?,
			"length" => length = Some(number()?),
			_ => {}
		}
	}
	let location = location.ok_or_else(|| "the external data has no `location`".to_owned())?;
	let needed = crate::checkpoint::element_width(tensor.data_type).and_then(|width| {
		tensor
			.dims
			.iter()
			.try_fold(width as u64, |count, &dim| count.checked_mul(u64::try_from(dim).ok()?))
	});
	let length = match (length, needed) {
		(Some(length), Some(needed)) if length != needed => {
			return Err(format!(
				"the external data has {length} bytes, its element type and dims need {needed}"
			));
		}
		(Some(length), _) | (None, Some(length)) => length,
		(None, None) => return Err("the external data has no `length`".to_owned()),
	};
	read(&data_path(model_path, location)?, offset, length)
}

/// Replaces the external data of `tensor` by `data` in `raw_data`.
pub fn inline(tensor: &mut TensorProto, data: Vec<u8>) {
	tensor.raw_data = data;
	tensor.external_data.clear();
	tensor.data_location = DataLocation::DEFAULT;
}

/// Calls `visit` for every tensor of `model` whose data is external: initializers and tensor
/// attributes of all graphs, subgraphs and functions.
pub fn for_each_external(model: &mut ModelProto, visit: &mut dyn FnMut(&mut TensorProto)) {
	if let Some(graph) = &mut model.graph {
		visit_graph(graph, visit);
	}
	for function in &mut model.functions {
		visit_nodes(&mut function.node, visit);
	}
}

fn visit_graph(graph: &mut GraphProto, visit: &mut dyn FnMut(&mut TensorProto)) {
	for tensor in graph.initializer.iter_mut().filter(|tensor| is_external(tensor)) {
		visit(tensor);
	}
	visit_nodes(&mut graph.node, visit);
}

fn visit_nodes(nodes: &mut [NodeProto], visit: &mut dyn FnMut(&mut TensorProto)) {
	for node in nodes {
		for AttributeProto { t, tensors, g, graphs, .. } in &mut node.attribute {
			for tensor in t.iter_mut().chain(tensors).filter(|tensor| is_external(tensor)) {
				visit(tensor);
			}
			for graph in g.iter_mut().map(|g| &mut **g).chain(graphs) {
				visit_graph(graph, visit);
			}
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::onnx::DataType;

	fn initializer(name: &str, bytes: usize) -> TensorProto {
		TensorProto {
			name: name.to_owned(),
			dims: vec![(bytes / 4) as i64],
			data_type: DataType::FLOAT,
			raw_data: (0..bytes).map(|i| i as u8).collect(),
			..TensorProto::default()
		}
	}

	fn model(initializers: Vec<TensorProto>) -> ModelProto {
		ModelProto {
			graph: Some(GraphProto { initializer: initializers, ..GraphProto::default() }),
			..ModelProto::default()
		}
	}

	#[test]
	fn rejects_locations_outside_the_model_directory_3_4() {
		for bad in ["", "/abs.data", "c:x.data", "dir\\x.data", "../x.data", "a/../x", "a//x", "a/"]
		{
			assert!(check_location(bad).is_err(), "{bad}");
		}
		for good in ["m.onnx.data", "weights/m.data", "./m.data"] {
			assert!(check_location(good).is_ok(), "{good}");
		}
	}

	#[test]
	fn data_path_is_next_to_the_model() {
		let path = data_path("out/m.onnx", "w/m.data").unwrap();
		assert_eq!(
			std::path::PathBuf::from(path),
			std::path::Path::new("out").join("w").join("m.data")
		);
		assert_eq!(data_path("m.onnx", "m.data").unwrap(), "m.data");
		assert!(data_path("-", "m.data").is_err());
	}

	#[test]
	fn moves_large_initializers_aligned_3_4() {
		let mut model =
			model(vec![initializer("small", 1020), initializer("a", 1028), initializer("b", 2048)]);
		let data = externalize(&mut model, "m.data");
		let graph = model.graph.as_ref().unwrap();
		assert_eq!(graph.initializer[0].raw_data.len(), 1020);
		assert!(!is_external(&graph.initializer[0]));
		let offsets: Vec<Vec<(String, String)>> = graph.initializer[1..]
			.iter()
			.map(|t| t.external_data.iter().map(|e| (e.key.clone(), e.value.clone())).collect())
			.collect();
		let pairs = |offset: &str, length: &str| {
			vec![
				("location".to_owned(), "m.data".to_owned()),
				("offset".to_owned(), offset.to_owned()),
				("length".to_owned(), length.to_owned()),
			]
		};
		assert_eq!(offsets, vec![pairs("0", "1028"), pairs("1088", "2048")]);
		assert_eq!(data.len(), 1088 + 2048);
		assert!(data[1028..1088].iter().all(|&b| b == 0));
		// read back through the data file
		let mut read = |path: &str, offset: u64, length: u64| {
			assert_eq!(path, "m.data");
			Ok(data[offset as usize..(offset + length) as usize].to_vec())
		};
		for (tensor, bytes) in graph.initializer[1..].iter().zip([1028, 2048]) {
			assert!(tensor.raw_data.is_empty() && is_external(tensor));
			let loaded = load(tensor, "m.onnx", &mut read).unwrap();
			assert_eq!(loaded, initializer("", bytes).raw_data);
		}
	}

	#[test]
	fn checks_the_entries_of_external_data() {
		let mut tensor = initializer("t", 8);
		tensor.raw_data.clear();
		tensor.data_location = DataLocation::EXTERNAL;
		let mut read = |_: &str, _: u64, length: u64| Ok(vec![0; length as usize]);
		assert!(load(&tensor, "m.onnx", &mut read).unwrap_err().contains("no `location`"));
		tensor.external_data = vec![entry("location", "d".into()), entry("checksum", "x".into())];
		assert_eq!(load(&tensor, "m.onnx", &mut read).unwrap().len(), 8);
		tensor.external_data.push(entry("length", "12".into()));
		assert!(load(&tensor, "m.onnx", &mut read).unwrap_err().contains("need 8"));
		tensor.external_data[2] = entry("offset", "-1".into());
		assert!(load(&tensor, "m.onnx", &mut read).unwrap_err().contains("no byte count"));
		tensor.external_data[0] = entry("location", "../d".into());
		tensor.external_data.pop();
		assert!(load(&tensor, "m.onnx", &mut read).unwrap_err().contains("directory"));
		tensor.dims = vec![i64::MAX, 4];
		tensor.external_data = vec![entry("location", "d".into())];
		assert!(load(&tensor, "m.onnx", &mut read).unwrap_err().contains("no `length`"));
	}
}
