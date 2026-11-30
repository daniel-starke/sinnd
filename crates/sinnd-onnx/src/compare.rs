//! Structural equality of ONNX models (interop §5.4): the round-trip guarantee is checked on the
//! exports of the original and of its import, which must be equal up to the names of nodes and
//! inner values.
//!
//! Every value gets a structural hash: graph inputs and initializers by name and type (inputs of
//! subgraphs and functions by position), a node output by its node's domain, operator (a call of
//! a model-local function by the hash of the function body), attributes, input hashes, output
//! count and output index. Two models are equal if they have the same opsets, graph inputs,
//! initializers (names, element types, dims; not the data), graph outputs (names, types and
//! hashes) and the same multiset of node hashes. Doc strings, metadata and node names are no
//! structure.

use crate::onnx::{
	AttributeProto, FunctionProto, GraphProto, ModelProto, NodeProto, TensorProto, TypeProto,
	ValueInfoProto,
};
use std::collections::BTreeMap;

/// Most nodes reported as missing per side.
const MAX_REPORTED_NODES: usize = 5;

/// Deepest nesting of subgraphs and function calls that is compared.
const MAX_DEPTH: usize = 64;

/// The structural differences of two models, as lines of text; empty if they are equal.
///
/// @param[in] original - the export of the original model
/// @param[in] other - the export of the import
pub fn structural_differences(original: &ModelProto, other: &ModelProto) -> Vec<String> {
	let mut differences = Vec::new();
	if original.ir_version != other.ir_version {
		differences.push(format!("IR version {} became {}", original.ir_version, other.ir_version));
	}
	let opsets = |model: &ModelProto| {
		let mut opsets: Vec<(String, i64)> =
			model.opset_import.iter().map(|o| (o.domain.clone(), o.version)).collect();
		opsets.sort();
		opsets
	};
	if opsets(original) != opsets(other) {
		differences.push(format!("opsets {:?} became {:?}", opsets(original), opsets(other)));
	}
	let (Some(a), Some(b)) = (&original.graph, &other.graph) else {
		if original.graph.is_some() != other.graph.is_some() {
			differences.push("only one model has a graph".to_owned());
		}
		return differences;
	};
	let a_summary = Hasher::new(&original.functions).main_graph(a);
	let b_summary = Hasher::new(&other.functions).main_graph(b);
	compare_lists("graph input", &a_summary.inputs, &b_summary.inputs, &mut differences);
	compare_lists(
		"initializer",
		&a_summary.initializers,
		&b_summary.initializers,
		&mut differences,
	);
	if a_summary.outputs.len() != b_summary.outputs.len() {
		differences.push(format!(
			"{} graph outputs became {}",
			a_summary.outputs.len(),
			b_summary.outputs.len()
		));
	}
	for ((a_name, a_hash), (b_name, b_hash)) in a_summary.outputs.iter().zip(&b_summary.outputs) {
		if a_name != b_name {
			differences.push(format!("graph output `{a_name}` became `{b_name}`"));
		} else if a_hash != b_hash {
			differences.push(format!("graph output `{a_name}` is computed differently"));
		}
	}
	let mut counts: BTreeMap<u64, i64> = BTreeMap::new();
	for (hash, _) in &a_summary.nodes {
		*counts.entry(*hash).or_default() += 1;
	}
	for (hash, _) in &b_summary.nodes {
		*counts.entry(*hash).or_default() -= 1;
	}
	for (side, summary, sign) in [("original", &a_summary, 1), ("import", &b_summary, -1)] {
		let mut left: BTreeMap<u64, i64> = counts.clone();
		let missing: Vec<&String> = summary
			.nodes
			.iter()
			.filter(|(hash, _)| {
				let count = left.entry(*hash).or_default();
				if *count * sign > 0 {
					*count -= sign;
					true
				} else {
					false
				}
			})
			.map(|(_, description)| description)
			.collect();
		if missing.is_empty() {
			continue;
		}
		let mut line = format!("{} nodes only in the {side}:", missing.len());
		for description in missing.iter().take(MAX_REPORTED_NODES) {
			line.push_str(&format!("\n    {description}"));
		}
		if missing.len() > MAX_REPORTED_NODES {
			line.push_str("\n    ...");
		}
		differences.push(line);
	}
	differences
}

fn compare_lists(what: &str, a: &[String], b: &[String], differences: &mut Vec<String>) {
	for item in a.iter().filter(|item| !b.contains(item)) {
		differences.push(format!("{what} {item} is only in the original"));
	}
	for item in b.iter().filter(|item| !a.contains(item)) {
		differences.push(format!("{what} {item} is only in the import"));
	}
}

/// The structure of the main graph.
struct Summary {
	/// `name: type`, sorted.
	inputs: Vec<String>,
	/// `name: type[dims]`, sorted.
	initializers: Vec<String>,
	/// Names and hashes, in order.
	outputs: Vec<(String, u64)>,
	/// Hash and description of every node, subgraph nodes included, in graph order.
	nodes: Vec<(u64, String)>,
}

/// 64-bit FNV-1a.
fn fnv(bytes: &[u8]) -> u64 {
	bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
		(hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
	})
}

fn type_text(r#type: &Option<TypeProto>) -> String {
	match r#type {
		Some(r#type) => format!("{type:?}"),
		None => "untyped".to_owned(),
	}
}

fn value_type(info: &ValueInfoProto) -> String {
	type_text(&info.r#type)
}

/// The data and type of a tensor without its name and docs.
fn tensor_text(tensor: &TensorProto) -> String {
	let canonical = TensorProto {
		name: String::new(),
		doc_string: String::new(),
		metadata_props: Vec::new(),
		..tensor.clone()
	};
	format!("{canonical:?}")
}

struct Hasher<'a> {
	functions: BTreeMap<(&'a str, &'a str), &'a FunctionProto>,
	function_hashes: BTreeMap<(String, String), u64>,
	nodes: Vec<(u64, String)>,
	depth: usize,
}

impl<'a> Hasher<'a> {
	fn new(functions: &'a [FunctionProto]) -> Self {
		let functions =
			functions.iter().map(|f| ((f.domain.as_str(), f.name.as_str()), f)).collect();
		Hasher { functions, function_hashes: BTreeMap::new(), nodes: Vec::new(), depth: 0 }
	}

	fn main_graph(mut self, graph: &GraphProto) -> Summary {
		let mut scope: BTreeMap<String, u64> = BTreeMap::new();
		let mut inputs = Vec::new();
		for input in &graph.input {
			let text = format!("`{}`: {}", input.name, value_type(input));
			scope.insert(input.name.clone(), fnv(format!("input {text}").as_bytes()));
			inputs.push(text);
		}
		let mut initializers = Vec::new();
		for tensor in &graph.initializer {
			let text = format!("`{}`: {}{:?}", tensor.name, tensor.data_type, tensor.dims);
			scope.insert(tensor.name.clone(), fnv(format!("initializer {text}").as_bytes()));
			initializers.push(text);
		}
		inputs.sort();
		initializers.sort();
		let scopes = vec![scope];
		let scopes = self.nodes_of(&graph.node, scopes);
		let outputs = graph
			.output
			.iter()
			.map(|output| {
				let hash = lookup(&scopes, &output.name);
				let typed = fnv(format!("{hash} {}", value_type(output)).as_bytes());
				(output.name.clone(), typed)
			})
			.collect();
		Summary { inputs, initializers, outputs, nodes: self.nodes }
	}

	/// Hashes `nodes` in order into the innermost scope; returns the scopes.
	fn nodes_of(
		&mut self,
		nodes: &[NodeProto],
		mut scopes: Vec<BTreeMap<String, u64>>,
	) -> Vec<BTreeMap<String, u64>> {
		for node in nodes {
			let hash = self.node(node, &scopes);
			self.nodes.push((hash, describe(node)));
			let Some(scope) = scopes.last_mut() else { break };
			for (index, output) in node.output.iter().enumerate() {
				if !output.is_empty() {
					scope.insert(output.clone(), fnv(format!("{hash} {index}").as_bytes()));
				}
			}
		}
		scopes
	}

	fn node(&mut self, node: &NodeProto, scopes: &[BTreeMap<String, u64>]) -> u64 {
		let operator = match self.function_hash(&node.domain, &node.op_type) {
			Some(body) => format!("function {body}"),
			None => format!("{}.{}", node.domain, node.op_type),
		};
		let mut text = format!("{operator} ->{}", node.output.len());
		for input in &node.input {
			let hash = if input.is_empty() { 0 } else { lookup(scopes, input) };
			text.push_str(&format!(" {hash}"));
		}
		let mut attributes: Vec<&AttributeProto> = node.attribute.iter().collect();
		attributes.sort_by(|a, b| a.name.cmp(&b.name));
		for attribute in attributes {
			text.push_str(&format!(" {}={}", attribute.name, self.attribute(attribute, scopes)));
		}
		fnv(text.as_bytes())
	}

	fn attribute(
		&mut self,
		attribute: &AttributeProto,
		scopes: &[BTreeMap<String, u64>],
	) -> String {
		let mut text = format!(
			"{:?} {} {} {:?} {:?} {:?} {:?} {:?}",
			attribute.r#type,
			attribute.f.to_bits(),
			attribute.i,
			attribute.s,
			attribute.floats.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
			attribute.ints,
			attribute.strings,
			attribute.ref_attr_name
		);
		if let Some(tensor) = &attribute.t {
			text.push_str(&tensor_text(tensor));
		}
		for tensor in &attribute.tensors {
			text.push_str(&tensor_text(tensor));
		}
		if let Some(tp) = &attribute.tp {
			text.push_str(&format!("{tp:?}"));
		}
		if let Some(graph) = &attribute.g {
			text.push_str(&format!(" graph {}", self.subgraph(graph, scopes)));
		}
		for graph in &attribute.graphs {
			text.push_str(&format!(" graph {}", self.subgraph(graph, scopes)));
		}
		text
	}

	/// A subgraph: inputs by position and type, outer values by their hashes, outputs.
	fn subgraph(&mut self, graph: &GraphProto, outer: &[BTreeMap<String, u64>]) -> u64 {
		if self.depth >= MAX_DEPTH {
			return 0;
		}
		self.depth += 1;
		let mut scope = BTreeMap::new();
		let mut text = String::from("subgraph");
		for (index, input) in graph.input.iter().enumerate() {
			let input_type = value_type(input);
			text.push_str(&format!(" in {input_type}"));
			scope.insert(input.name.clone(), fnv(format!("input {index} {input_type}").as_bytes()));
		}
		for tensor in &graph.initializer {
			scope.insert(tensor.name.clone(), fnv(tensor_text(tensor).as_bytes()));
		}
		let mut scopes = outer.to_vec();
		scopes.push(scope);
		let scopes = self.nodes_of(&graph.node, scopes);
		for output in &graph.output {
			let hash = lookup(&scopes, &output.name);
			text.push_str(&format!(" out {hash} {}", value_type(output)));
		}
		self.depth -= 1;
		fnv(text.as_bytes())
	}

	/// The hash of the body of the model-local function `domain.name`, `None` for operators.
	fn function_hash(&mut self, domain: &str, name: &str) -> Option<u64> {
		let key = (domain.to_owned(), name.to_owned());
		if let Some(&hash) = self.function_hashes.get(&key) {
			return Some(hash);
		}
		let function = *self.functions.get(&(domain, name))?;
		if self.depth >= MAX_DEPTH {
			return Some(0);
		}
		self.depth += 1;
		// the nodes of a body count once, not per call
		let outer_nodes = std::mem::take(&mut self.nodes);
		let mut scope = BTreeMap::new();
		for (index, input) in function.input.iter().enumerate() {
			scope.insert(input.clone(), fnv(format!("function input {index}").as_bytes()));
		}
		let scopes = self.nodes_of(&function.node, vec![scope]);
		let mut text = format!("function ->{}", function.output.len());
		for output in &function.output {
			text.push_str(&format!(" {}", lookup(&scopes, output)));
		}
		for info in &function.value_info {
			text.push_str(&format!(" {}", value_type(info)));
		}
		let body_nodes = std::mem::replace(&mut self.nodes, outer_nodes);
		for (hash, _) in body_nodes {
			text.push_str(&format!(" {hash}"));
		}
		self.depth -= 1;
		let hash = fnv(text.as_bytes());
		self.function_hashes.insert(key, hash);
		Some(hash)
	}
}

/// The hash of the value `name`, from the innermost scope that has it; an unknown name hashes
/// its name (such models do not decode as imports anyway).
fn lookup(scopes: &[BTreeMap<String, u64>], name: &str) -> u64 {
	scopes
		.iter()
		.rev()
		.find_map(|scope| scope.get(name).copied())
		.unwrap_or_else(|| fnv(format!("unknown {name}").as_bytes()))
}

fn describe(node: &NodeProto) -> String {
	let domain = if node.domain.is_empty() { String::new() } else { format!("{}.", node.domain) };
	format!("[{}] {domain}{}({})", node.name, node.op_type, node.input.join(", "))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::onnx::{DataType, ValueInfoProto};

	fn node(op_type: &str, inputs: &[&str], output: &str) -> NodeProto {
		NodeProto {
			input: inputs.iter().map(|s| (*s).to_owned()).collect(),
			output: vec![output.to_owned()],
			name: format!("node {output}"),
			op_type: op_type.to_owned(),
			..NodeProto::default()
		}
	}

	fn model(nodes: Vec<NodeProto>, output: &str) -> ModelProto {
		ModelProto {
			ir_version: 11,
			graph: Some(GraphProto {
				node: nodes,
				input: vec![ValueInfoProto::tensor("x", DataType::FLOAT, None)],
				output: vec![ValueInfoProto::tensor(output, DataType::FLOAT, None)],
				..GraphProto::default()
			}),
			..ModelProto::default()
		}
	}

	/// interop §5.4: inner names do not matter, operators and wiring do
	#[test]
	fn compares_structure_not_names_5_4() {
		let a = model(vec![node("Relu", &["x"], "h"), node("Neg", &["h"], "y")], "y");
		let b = model(vec![node("Relu", &["x"], "other"), node("Neg", &["other"], "y")], "y");
		assert_eq!(structural_differences(&a, &b), Vec::<String>::new());
		let c = model(vec![node("Relu", &["x"], "h"), node("Abs", &["h"], "y")], "y");
		let differences = structural_differences(&a, &c);
		assert_eq!(differences.len(), 3, "{differences:?}");
		assert!(differences[0].contains("computed differently"));
		assert!(differences[1].contains("[node y] Neg(h)"));
		let swapped = model(vec![node("Neg", &["x"], "h"), node("Relu", &["h"], "y")], "y");
		assert!(!structural_differences(&a, &swapped).is_empty());
	}
}
