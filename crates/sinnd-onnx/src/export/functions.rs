//! Layers as model-local functions (interop §3.1, `--functions`): every distinct elaborated layer
//! instantiation becomes one `FunctionProto` of the domain `sinnd.local`, and its calls become
//! nodes of that function.
//!
//! ONNX functions have no initializers and see no outer values, so the parameters and states of
//! the layer (also those of shared instances it uses) are extra function inputs after the tensor
//! inputs, and symbolic dims are computed from the function's own inputs. Names inside a function
//! are the stable ids relative to the layer call, so equal instantiations give equal bodies; the
//! function is named after the layer and its hyper-parameters (`Block__heads8_causal1`), with
//! `__2`, `__3`, ... for different bodies under one name. A layer whose body cannot be expressed
//! this way (a symbolic dim without source among its inputs) is inlined instead.

use super::emit::{Body, Emitted};
use super::lower::{GraphCx, Slot};
use super::{Exporter, LOCAL_DOMAIN, Lower};
use crate::onnx::{FunctionProto, OperatorSetIdProto, StringStringEntryProto};
use sinnd::diag::Diagnostics;
use sinnd::graph::{Graph, Node, NodeId, NodeKind, Producer, ValueId};
use sinnd::statics::Value;
use std::collections::{BTreeMap, BTreeSet};

/// A part of a function name for a hyper-parameter value: identifier characters only; a layer
/// value is named after its layer.
fn value_suffix(value: &Value, layer_name: &dyn Fn(usize) -> String) -> String {
	let text = match value {
		Value::Bool(Some(flag)) => u8::from(*flag).to_string(),
		Value::Symbol(name) | Value::Str(name) => name.clone(),
		Value::Tuple(items) => {
			items.iter().map(|item| value_suffix(item, layer_name)).collect::<Vec<_>>().join("x")
		}
		Value::Nothing => "none".to_owned(),
		Value::Layer(layer) => layer_name(layer.0 as usize),
		other => other.to_string(),
	};
	text.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect()
}

/// The name of a function: the layer and its hyper-parameters (interop §3.1).
fn function_name(cx: &GraphCx, layer: &str, hparams: &[(String, Value)]) -> String {
	let layer_name = |index: usize| {
		let definition = cx.graph.layer_values.get(index).and_then(|value| value.definition);
		let definition = definition.and_then(|id| cx.unit.program.definition(id));
		definition.map_or_else(|| "layer".to_owned(), |d| d.name.name.clone())
	};
	let mut name = layer.to_owned();
	for (index, (hparam, value)) in hparams.iter().enumerate() {
		name.push_str(if index == 0 { "__" } else { "_" });
		name.push_str(hparam);
		name.push_str(&value_suffix(value, &layer_name));
	}
	name
}

/// Returns `true` if `node` lies inside the container `container`.
fn inside(graph: &Graph, container: NodeId, node: NodeId) -> bool {
	let mut current = graph.node(node).and_then(|n| n.parent);
	while let Some(parent) = current {
		if parent == container {
			return true;
		}
		current = graph.node(parent).and_then(|n| n.parent);
	}
	false
}

impl Exporter<'_> {
	/// Exports a layer call as a call of a function; `false` if the layer is inlined instead.
	pub fn lower_function(&mut self, cx: &mut GraphCx, node: &Node) -> Lower<bool> {
		let NodeKind::Layer { definition, hparams, .. } = &node.kind else { return Ok(false) };
		if cx.decomposition {
			return Ok(false);
		}
		let graph = cx.graph.clone();
		let Some(layer_id) = graph.find(&node.id) else { return Ok(false) };
		let layer = cx
			.unit
			.program
			.definition(*definition)
			.map(|d| d.name.name.clone())
			.unwrap_or_default();
		// the values the body uses from outside: tensor inputs, then parameters
		let mut tensors: Vec<(String, ValueId)> = Vec::new();
		for input in &node.inputs {
			if let Some(value) = input.value
				&& !tensors.iter().any(|(_, known)| *known == value)
			{
				tensors.push((input.name.clone(), value));
			}
		}
		let mut params: BTreeMap<ValueId, String> = BTreeMap::new();
		for (index, inner) in graph.nodes.iter().enumerate() {
			if !inside(&graph, layer_id, NodeId(index as u32)) {
				continue;
			}
			let mut used: Vec<ValueId> =
				inner.inputs.iter().filter_map(|input| input.value).collect();
			if let NodeKind::Op { params: op_params, .. } = &inner.kind {
				used.extend(op_params.iter().map(|(_, value)| *value));
			}
			if let NodeKind::Param { .. } = &inner.kind {
				used.extend(inner.outputs.iter().copied());
			}
			for value in used {
				let Some(info) = graph.value(value) else { continue };
				let producer = match info.producer {
					Producer::Node { node, .. } => graph.node(node),
					Producer::Body { .. } => None,
				};
				if let Some(Node { kind: NodeKind::Param { member_path, .. }, .. }) = producer {
					params.insert(value, member_path.clone());
				}
			}
		}
		let mut callee = GraphCx::new(
			cx.unit.clone(),
			graph.clone(),
			Some((node.id.clone(), layer.clone())),
			false,
		);
		callee.groups = Vec::new();
		// the function body is built apart from the graph: own bodies, names and dim sources
		let saved_bodies = std::mem::replace(&mut self.bodies, vec![Body::default()]);
		let saved_names = std::mem::take(&mut self.used_names);
		let saved_nodes = std::mem::take(&mut self.used_node_names);
		let saved_sources = std::mem::take(&mut self.dim_sources);
		let saved_whole = self.whole.clone();
		let saved_metadata = std::mem::take(&mut self.metadata);
		let saved_diagnostics = std::mem::replace(self.diagnostics, Diagnostics::new());
		let saved_in_function = std::mem::replace(&mut self.in_function, true);
		let built = self.function_body(cx, &mut callee, node, &tensors, &params, &layer);
		self.in_function = saved_in_function;
		let found = std::mem::replace(self.diagnostics, saved_diagnostics);
		let metadata = std::mem::replace(&mut self.metadata, saved_metadata);
		self.bodies = saved_bodies;
		self.used_names = saved_names;
		self.used_node_names = saved_nodes;
		self.dim_sources = saved_sources;
		self.whole = saved_whole;
		let Ok((inputs, mut function)) = built else {
			// interop §3.1: what a function cannot express is inlined
			return Ok(false);
		};
		for diagnostic in found.items() {
			self.diagnostics.push(diagnostic.clone());
		}
		function.metadata_props = metadata;
		// interop §3.5: docstrings go to the functions too
		let doc = cx.unit.program.definition(*definition).and_then(|d| d.docstring());
		function.doc_string = doc.map(|doc| doc.value.clone()).unwrap_or_default();
		let base = function_name(cx, &layer, hparams);
		let name = self.add_function(base, function);
		let outputs: Vec<(String, sinnd::statics::ShapeValue)> = node
			.outputs
			.iter()
			.map(|&value| {
				let shape = graph
					.value(value)
					.map_or_else(sinnd::statics::ShapeValue::unknown, |i| i.shape.clone());
				(self.fresh(&cx.value_name(value)), shape)
			})
			.collect();
		let output_types: Vec<_> = self.function_output_types.clone();
		self.set_layer_meta(node);
		let node_name = self.fresh_node(&cx.id(&node.id));
		let names = outputs.iter().map(|(name, _)| name.clone()).collect();
		self.push_node(&name, LOCAL_DOMAIN, node_name, inputs, names, Vec::new());
		for ((&value, (output, shape)), (dtype, whole)) in
			node.outputs.iter().zip(outputs).zip(output_types)
		{
			if let Some(whole) = whole {
				self.whole.insert(output.clone(), whole);
			}
			cx.slots.insert(value, Slot::Value(Emitted { name: output, dtype, shape }));
		}
		Ok(true)
	}

	/// Builds the body of the function of a layer call; returns the caller's input names and the
	/// function without name.
	fn function_body(
		&mut self,
		cx: &mut GraphCx,
		callee: &mut GraphCx,
		node: &Node,
		tensors: &[(String, ValueId)],
		params: &BTreeMap<ValueId, String>,
		layer: &str,
	) -> Lower<(Vec<String>, FunctionProto)> {
		let instance_path = match &node.kind {
			NodeKind::Layer { instance, .. } => {
				cx.graph.instance(*instance).map(|i| i.path.clone()).unwrap_or_default()
			}
			_ => String::new(),
		};
		// the names of the function are apart from those of the caller
		let caller_whole = std::mem::take(&mut self.whole);
		let mut caller_inputs = Vec::new();
		let mut inputs = Vec::new();
		let mut seen = BTreeSet::new();
		for (name, value) in tensors {
			let Some(slot) = cx.slots.get(value).cloned() else { return Err(super::Reported) };
			match slot {
				// interop §2.2: a static scalar stays a constant inside
				Slot::Const(constant) => {
					callee.slots.insert(*value, Slot::Const(constant));
				}
				Slot::Value(emitted) => {
					let mut local = name.clone();
					while !seen.insert(local.clone()) {
						local.push('_');
					}
					self.used_names.insert(local.clone());
					let inner =
						Emitted { name: local, dtype: emitted.dtype, shape: emitted.shape.clone() };
					self.add_dim_sources(&inner);
					if let Some(&whole) = caller_whole.get(&emitted.name) {
						self.whole.insert(inner.name.clone(), whole);
					}
					callee.slots.insert(*value, Slot::Value(inner.clone()));
					caller_inputs.push(emitted.name);
					inputs.push(inner);
				}
			}
		}
		for (value, member_path) in params {
			let Some(Slot::Value(emitted)) = cx.slots.get(value).cloned() else {
				return Err(super::Reported);
			};
			// interop §3.6: paths below the layer instance are relative to it
			let prefix = format!("{instance_path}/");
			let local = member_path
				.strip_prefix(&prefix)
				.or_else(|| member_path.strip_prefix(&format!("{instance_path}.")))
				.unwrap_or(member_path)
				.to_owned();
			self.used_names.insert(local.clone());
			let inner = Emitted { name: local, dtype: emitted.dtype, shape: emitted.shape.clone() };
			callee.slots.insert(*value, Slot::Value(inner.clone()));
			caller_inputs.push(emitted.name);
			inputs.push(inner);
		}
		for input in &inputs {
			self.body_input(&input.name);
		}
		self.lower_nodes(callee, &node.children)?;
		let mut outputs = Vec::with_capacity(node.outputs.len());
		for &value in &node.outputs {
			outputs.push(self.materialize(callee, value, None, node.span)?);
		}
		self.function_output_types = outputs
			.iter()
			.map(|output| (output.dtype, self.whole.get(&output.name).copied()))
			.collect();
		let body = self.finish_body(layer.to_owned(), inputs, outputs);
		let mut opset_import =
			vec![OperatorSetIdProto { domain: String::new(), version: self.options.opset }];
		let mut domains: BTreeSet<&str> =
			body.node.iter().map(|n| n.domain.as_str()).filter(|d| !d.is_empty()).collect();
		domains.extend(
			self.domains
				.keys()
				.map(String::as_str)
				.filter(|d| body.node.iter().any(|n| n.domain == *d)),
		);
		for domain in domains {
			let version = self.domains.get(domain).copied().unwrap_or(1);
			opset_import.push(OperatorSetIdProto { domain: domain.to_owned(), version });
		}
		let function = FunctionProto {
			input: body.input.iter().map(|info| info.name.clone()).collect(),
			output: body.output.iter().map(|info| info.name.clone()).collect(),
			node: body.node,
			opset_import,
			domain: LOCAL_DOMAIN.to_owned(),
			value_info: body.input.into_iter().chain(body.output).collect(),
			..FunctionProto::default()
		};
		Ok((caller_inputs, function))
	}

	/// Adds a function under `base`, or returns the name of an equal one (interop §3.1).
	fn add_function(&mut self, base: String, mut function: FunctionProto) -> String {
		let mut index = 1;
		loop {
			let name = if index == 1 { base.clone() } else { format!("{base}__{index}") };
			match self.functions.iter().find(|known| known.name == name) {
				Some(known) => {
					let same = FunctionProto { name: name.clone(), ..function.clone() };
					if *known == same {
						return name;
					}
				}
				None => {
					function.name = name.clone();
					self.domains.insert(LOCAL_DOMAIN.to_owned(), 1);
					self.functions.push(function);
					return name;
				}
			}
			index += 1;
		}
	}

	/// The annotations of a layer call go to its function call node (interop §3.5).
	fn set_layer_meta(&mut self, node: &Node) {
		let metadata = node
			.annotations
			.iter()
			.map(|annotation| StringStringEntryProto {
				key: format!("sinnd.{}", annotation.name),
				value: super::lower::annotation_text(annotation),
			})
			.collect();
		self.meta = super::emit::NodeMeta { doc: node.doc.clone().unwrap_or_default(), metadata };
	}
}
