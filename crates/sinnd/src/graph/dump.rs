//! Text dump of a [`Graph`]: one line per node, children indented below their container, values
//! by their stable names. The format is stable; golden tests and `sinnd-check --dump graph` use it.
//!
//! ```text
//! model GPT
//!   hparam vocab = 50257
//!   input GPT/tokens: [N, T]
//!   op GPT/embed = Embedding(tokens=GPT/tokens; num=50257, dim=768) -> GPT/embed: [N, T, 768]
//!   for GPT/for × 12
//!     iteration GPT/for[0]
//!       layer GPT/for[0]/Block = Block(x=GPT/x; heads=12, ...) -> GPT/for[0]/Block/y
//! ```

use super::{Graph, Node, NodeId, NodeInput, NodeKind, ValueId};
use crate::format::quote;
use crate::modules::{DefinitionId, Program};
use crate::statics::Value;
use std::fmt::Write;

/// Dumps a graph; `program` names its definitions.
///
/// @param[in] graph - elaborated graph
/// @param[in] program - the program it was elaborated from
pub fn dump(graph: &Graph, program: &Program) -> String {
	let mut dumper = Dumper { graph, program, out: String::new() };
	dumper.graph();
	dumper.out
}

struct Dumper<'a> {
	graph: &'a Graph,
	program: &'a Program,
	out: String,
}

impl Dumper<'_> {
	fn line(&mut self, depth: usize, text: &str) {
		for _ in 0..depth {
			self.out.push_str("  ");
		}
		self.out.push_str(text);
		self.out.push('\n');
	}

	fn definition_name(&self, id: DefinitionId) -> String {
		self.program.definition(id).map_or_else(|| "?".to_owned(), |d| d.name.name.clone())
	}

	fn value_name(&self, value: ValueId) -> String {
		self.graph.value(value).map_or_else(|| "?".to_owned(), |info| info.name.clone())
	}

	fn typed_value(&self, value: ValueId) -> String {
		match self.graph.value(value) {
			Some(info) => format!("{}: {}", info.name, info.shape),
			None => "?".to_owned(),
		}
	}

	fn static_value(&self, value: &Value) -> String {
		match value {
			Value::Layer(layer) => {
				let Some(info) = self.graph.layer_values.get(layer.0 as usize) else {
					return value.to_string();
				};
				if let Some(instance) = info.instance.and_then(|i| self.graph.instance(i)) {
					return format!("<instance {}>", instance.path);
				}
				let name =
					info.definition.map_or_else(|| "?".to_owned(), |d| self.definition_name(d));
				if info.hparams.is_empty() {
					return name;
				}
				let args: Vec<String> = info
					.hparams
					.iter()
					.map(|(arg, value)| match arg {
						Some(arg) => format!("{arg}={}", self.static_value(value)),
						None => self.static_value(value),
					})
					.collect();
				format!("{name}(; {})", args.join(", "))
			}
			Value::Tuple(items) => {
				let items: Vec<String> = items.iter().map(|item| self.static_value(item)).collect();
				match items.as_slice() {
					[single] => format!("({single},)"),
					_ => format!("({})", items.join(", ")),
				}
			}
			other => other.to_string(),
		}
	}

	fn inputs(&self, inputs: &[NodeInput]) -> Vec<String> {
		inputs
			.iter()
			.map(|input| match input.value {
				Some(value) => format!("{}={}", input.name, self.value_name(value)),
				None => format!("{}=nothing", input.name),
			})
			.collect()
	}

	fn hparams(&self, hparams: &[(String, Value)]) -> Vec<String> {
		hparams.iter().map(|(name, value)| format!("{name}={}", self.static_value(value))).collect()
	}

	/// `(inputs; hparams)`
	fn arguments(&self, inputs: &[NodeInput], hparams: &[(String, Value)]) -> String {
		let inputs = self.inputs(inputs).join(", ");
		let hparams = self.hparams(hparams).join(", ");
		match (inputs.is_empty(), hparams.is_empty()) {
			(_, true) => format!("({inputs})"),
			(true, false) => format!("(; {hparams})"),
			(false, false) => format!("({inputs}; {hparams})"),
		}
	}

	fn outputs(&self, node: &Node) -> String {
		if node.outputs.is_empty() {
			return String::new();
		}
		let outputs: Vec<String> = node.outputs.iter().map(|v| self.typed_value(*v)).collect();
		format!(" -> {}", outputs.join(", "))
	}

	fn graph(&mut self) {
		let graph = self.graph;
		self.line(0, &format!("model {}", graph.name));
		if let Some(doc) = &graph.doc {
			self.line(1, &format!("doc {}", quote(doc, false)));
		}
		for (name, value) in &graph.hparams {
			let text = format!("hparam {name} = {}", self.static_value(value));
			self.line(1, &text);
		}
		for root in &graph.roots {
			self.node(*root, 1);
		}
		for (name, value) in &graph.outputs {
			let text = format!("output {name} = {}", self.typed_value(*value));
			self.line(1, &text);
		}
	}

	fn node(&mut self, id: NodeId, depth: usize) {
		let Some(node) = self.graph.node(id) else { return };
		let mut text = self.node_text(node);
		for annotation in &node.annotations {
			let args: Vec<String> = annotation
				.args
				.iter()
				.map(|(name, value)| match name {
					Some(name) => format!("{name}={}", self.static_value(value)),
					None => self.static_value(value),
				})
				.collect();
			match args.is_empty() {
				true => write!(text, " @{}", annotation.name),
				false => write!(text, " @{}({})", annotation.name, args.join(", ")),
			}
			.ok();
		}
		self.line(depth, &text);
		if let Some(doc) = &node.doc {
			self.line(depth + 1, &format!("doc {}", quote(doc, false)));
		}
		self.wiring(node, depth + 1);
		for child in &node.children {
			self.node(*child, depth + 1);
		}
	}

	fn node_text(&self, node: &Node) -> String {
		let id = &node.id;
		match &node.kind {
			NodeKind::Input { .. } => {
				let outputs: Vec<String> =
					node.outputs.iter().map(|v| self.typed_value(*v)).collect();
				format!("input {}", outputs.join(", "))
			}
			NodeKind::Const { value } => {
				format!("const {id} = {}{}", self.static_value(value), self.outputs(node))
			}
			NodeKind::Param { kind, member_path, .. } => {
				format!("{} {member_path}{}", kind.as_str(), self.outputs(node))
			}
			NodeKind::Op { definition, instance, operator, hparams, params, .. } => {
				let mut text = format!("op {id} = {}", self.definition_name(*definition));
				if let Some(operator) = operator {
					write!(text, " {}", quote(operator, false)).ok();
				}
				text.push_str(&self.arguments(&node.inputs, hparams));
				if let Some(instance) = instance.and_then(|i| self.graph.instance(i))
					&& instance.shared
				{
					write!(text, " shared {}", instance.path).ok();
				}
				if !params.is_empty() {
					let params: Vec<String> = params
						.iter()
						.map(|(name, value)| format!("{name}={}", self.value_name(*value)))
						.collect();
					write!(text, " params({})", params.join(", ")).ok();
				}
				text.push_str(&self.outputs(node));
				text
			}
			NodeKind::Index { indices } => {
				let indices: Vec<String> = indices
					.iter()
					.map(|index| match index {
						crate::statics::TensorIndex::Single(value) => value.to_string(),
						crate::statics::TensorIndex::Slice { range, .. } => range.to_string(),
						crate::statics::TensorIndex::Full => ":".to_owned(),
						crate::statics::TensorIndex::Rest => "...".to_owned(),
					})
					.collect();
				let input = match node.inputs.first().and_then(|input| input.value) {
					Some(value) => self.value_name(value),
					None => "?".to_owned(),
				};
				format!("index {id} = {input}[{}]{}", indices.join(", "), self.outputs(node))
			}
			NodeKind::Rearrange { from, to } => {
				let input = match node.inputs.first().and_then(|input| input.value) {
					Some(value) => self.value_name(value),
					None => "?".to_owned(),
				};
				format!(
					"rearrange {id} = {input} {} -> {}{}",
					crate::rearrange::display_pattern(from),
					crate::rearrange::display_pattern(to),
					self.outputs(node)
				)
			}
			NodeKind::Layer { definition, instance, hparams, .. } => {
				let mut text = format!("layer {id} = {}", self.definition_name(*definition));
				text.push_str(&self.arguments(&node.inputs, hparams));
				if let Some(instance) = self.graph.instance(*instance)
					&& instance.shared
				{
					write!(text, " shared {}", instance.path).ok();
				}
				let outputs: Vec<String> =
					node.outputs.iter().map(|v| self.value_name(*v)).collect();
				if !outputs.is_empty() {
					write!(text, " -> {}", outputs.join(", ")).ok();
				}
				text
			}
			NodeKind::For { count } => format!("for {id} × {count}"),
			NodeKind::Iteration { .. } => format!("iteration {id}"),
			NodeKind::Scan { axis, reverse, .. } => {
				let inputs = self.inputs(&node.inputs).join(", ");
				format!("scan {id} axis={axis} reverse={reverse} ({inputs}){}", self.outputs(node))
			}
			NodeKind::While { max, axis, .. } => {
				let inputs = self.inputs(&node.inputs).join(", ");
				let max = max.as_ref().map_or_else(String::new, |max| format!(" max={max}"));
				format!("while {id}{max} axis={axis} ({inputs}){}", self.outputs(node))
			}
			NodeKind::Cond { .. } => {
				let inputs = self.inputs(&node.inputs).join(", ");
				format!("cond {id} ({inputs}){}", self.outputs(node))
			}
			NodeKind::Lane { .. } => format!("lane {id}"),
			NodeKind::Group { title } => format!("group {id} {}", quote(title, false)),
			NodeKind::Cluster => format!("cluster {id}"),
		}
	}

	/// The values inside the body of a loop or `cond` frame.
	fn wiring(&mut self, node: &Node, depth: usize) {
		let body = match &node.kind {
			NodeKind::Scan { body, .. } => Some(body),
			NodeKind::While { body, condition, .. } => {
				if let Some(condition) = condition {
					let text = format!("condition {}", self.value_name(*condition));
					self.line(depth, &text);
				}
				Some(body)
			}
			NodeKind::Cond { merged } => {
				for merged in merged {
					let lanes: Vec<String> =
						merged.lanes.iter().map(|v| self.value_name(*v)).collect();
					let text = format!("merge {} = {}", merged.name, lanes.join(" | "));
					self.line(depth, &text);
				}
				None
			}
			_ => None,
		};
		let Some(body) = body else { return };
		for element in &body.elements {
			let text = format!("element {}", self.typed_value(*element));
			self.line(depth, &text);
		}
		for carried in &body.carried {
			let text = format!(
				"carry {} = {} -> {}",
				carried.name,
				self.typed_value(carried.inner),
				self.value_name(carried.last)
			);
			self.line(depth, &text);
		}
		for value in &body.yields {
			let text = format!("yield {}", self.value_name(*value));
			self.line(depth, &text);
		}
	}
}
